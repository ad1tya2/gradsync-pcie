"""NCCL 2.29.3 and 16-byte alignment, isolated from training.

    torchrun --standalone --nproc_per_node=4 bench/nccl_align.py --out-dir DIR [--tag idle] [--ops a2a,ag,rs]
        [--sweeps size,offset] [--groups 774M_block,1MB] [--residues 0,4] [--reps 25] [--warmup 5] [--contend 4096]
    CPU dry run (tests): ... --backend gloo --device cpu --scale 1e-3

Why: in training, dz's int8 all-to-all chunks 4 bytes off 16-byte alignment cost 180.5 vs 83.1 ms of kernel time per
774M step, and a 350M all-gather unit 8 bytes off cost ~3% end to end. This measures the collectives alone.

Two sweeps, kept separate:
  size    the per-rank chunk is base + r bytes, base = the real size rounded down to 256 B, r in --residues (default
          0,1,2,4,8,12; all-to-all also 16,32,64,128 for mod 32/64/128), plus the real size unpadded and padded to 16 B
          as dz builds them (rows 'real' / 'real_pad'). Buffers start 256-B aligned. A chunk of b bytes puts peer j's
          slice at j*b, so r != 0 misaligns every slice but the first.
  offset  the per-rank chunk is a multiple of 256 B; the buffer start is shifted by --offsets bytes (0,1,2,4,8,16)
          inside a larger uint8 allocation, applied to the input only, the output only, or both ('where').
Collectives: all_to_all_single (uint8; chunk = bytes sent to each peer), all_gather_into_tensor (uint8; chunk = bytes
contributed per rank), reduce_scatter_tensor (fp16; chunk = output elements per rank, so residues and offsets are in
elements: byte residue = 2x). Real sizes come from the model layout (dz_sizes below, mirrors train/delta_z.py:
_Group pads each group to world*block elements, int8 payload S + S/block*4 bytes, grow_bytes / _pad16 pad it to 16,
--dz-coalesce 4 units in forward order root, h.0, ...).

Timing: every (op, sweep, group) block preallocates all variants and runs them interleaved
rep by rep in rotating order. Per call: stream sync, gloo barrier, CUDA events on the current stream around the one
collective (torch makes the current stream wait for NCCL's), max over ranks. --warmup reps discarded, --reps kept;
median, IQR, min, max. Each call runs under faulthandler.dump_traceback_later(--call-timeout, exit=True) (a Python
signal handler cannot fire inside a blocked NCCL call). The first warmup rep checks every variant's output exactly.
--contend D: each call runs under a D x D fp16 GEMM chain on a side stream (started before the collective, sized to
outlast it; 'covered' = fraction of reps the chain outlasted), as in training where the collectives share SMs.
Output: DIR/align_<tag>.json (collect_meta) and DIR/align_<tag>.md, both rewritten after every block.
"""
import argparse
import faulthandler
import json
import math
import os
import statistics
import sys
import time

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train.model import CONFIGS  # noqa: E402

MB = 2 ** 20
RESIDUES = (0, 1, 2, 4, 8, 12)
A2A_EXTRA = (16, 32, 64, 128)
RS_RESIDUES = (0, 1, 2, 4, 6, 8)  # fp16 elements = 0, 2, 4, 8, 12, 16 bytes
OFFSETS = (0, 1, 2, 4, 8, 16)
ROUND_MB = (1, 8, 32)


# -- sizes (pure; tests/test_nccl_align.py) -------------------------------------------------------------------------
def group_numels(model):
    """Parameter counts of dz's groups [root, h.0, ..., h.L-1] for train/model.py's GPT (biases, tied head)."""
    c = CONFIGS[model]
    d = c.n_embd
    block = 12 * d * d + 13 * d  # c_attn 3d^2+3d, attn c_proj d^2+d, c_fc 4d^2+4d, mlp c_proj 4d^2+d, 2 LayerNorms 4d
    root = c.vocab_size * d + c.block_size * d + 2 * d  # wte (= lm_head), wpe, ln_f
    return [("root", root)] + [(f"h.{i}", block) for i in range(c.n_layer)]


def pad16(n):
    return -(-n // 16) * 16


def dz_sizes(model, world=4, block=128, coalesce=4):
    """Per group: S (shard elements), int8 payload bytes (S + S/block*4), padded to 16. Per unit of `coalesce`
    groups: all-gather chunk bytes, unpadded (PAIA_DZ_AG_PAD=0) and padded (default)."""
    q = world * block
    groups = []
    for name, n in group_numels(model):
        S = -(-n // q) * q // world
        pl = S + S // block * 4
        groups.append(dict(name=name, numel=n, S=S, payload=pl, payload_pad=pad16(pl)))
    units = []
    for i in range(0, len(groups), coalesce):
        u = groups[i:i + coalesce]
        units.append(dict(name=u[0]["name"] if len(u) == 1 else f"{u[0]['name']}-{u[-1]['name']}",
                          bytes=sum(g["payload"] for g in u), bytes_pad=sum(g["payload_pad"] for g in u)))
    return {"groups": groups, "units": units}


def real_groups(op, models=("350M", "774M")):
    """Real per-rank chunk sizes for `op`: [(group name, chunk unpadded, chunk padded)], units: bytes (a2a, ag) or
    fp16 elements (rs)."""
    out = []
    for m in models:
        z = dz_sizes(m)
        g = {x["name"]: x for x in z["groups"]}
        if op == "a2a":  # int8 gradient all-to-all: grow_bytes(S) per destination rank
            out += [(f"{m}_block", g["h.0"]["payload"], g["h.0"]["payload_pad"]),
                    (f"{m}_root", g["root"]["payload"], g["root"]["payload_pad"])]
        elif op == "ag":  # int8 weight-delta all-gather, coalesce 4
            u = z["units"]
            out += [(f"{m}_unit0", u[0]["bytes"], u[0]["bytes_pad"]), (f"{m}_unit1", u[1]["bytes"], u[1]["bytes_pad"]),
                    (f"{m}_unit_last", u[-1]["bytes"], u[-1]["bytes_pad"])]
        elif op == "rs":  # fp16 gradient reduce-scatter (dz default): S elements out per rank, always 128-aligned
            out += [(f"{m}_block", g["h.0"]["S"], g["h.0"]["S"])]
    return out


def elem_size(op):
    return 2 if op == "rs" else 1


def size_variants(op, real, real_pad, residues):
    """Variants of the size sweep: (label, chunk elements). base = real rounded down to 256 B."""
    es = elem_size(op)
    unit = 256 // es
    base = real // unit * unit
    v = [(f"r{r}", base + r) for r in residues]
    if real != real_pad:
        v += [("real", real), ("real_pad", real_pad)]
    elif real % unit not in residues:
        v += [("real", real)]
    return base, v


def offset_variants(offsets, wheres=("both", "in", "out")):
    """(label, offset, where): offset 0 once; every other offset for each `where`."""
    v = [("o0", 0, "none")]
    for o in offsets:
        if o:
            v += [(f"o{o}_{w}", o, w) for w in wheres]
    return v


def buffers(op, n, world):
    """(input elements, output elements) for a per-rank chunk of n elements."""
    return {"a2a": (world * n, world * n), "ag": (n, world * n), "rs": (world * n, n)}[op]


def aligned_view(numel, dtype, off_elems, device, align=256):
    """1-D tensor of `numel` elements whose start is `off_elems` elements past a 256-B boundary (slice of a larger
    uint8 allocation)."""
    es = torch.empty((), dtype=dtype).element_size()
    raw = torch.empty(numel * es + off_elems * es + 2 * align, dtype=torch.uint8, device=device)
    shift = (-raw.data_ptr()) % align
    lo = shift + off_elems * es
    return raw[lo:lo + numel * es].view(dtype)


def iqr(xs):
    s = sorted(xs)
    if len(s) < 4:
        return s[0], s[-1]
    q = statistics.quantiles(s, n=4)
    return q[0], q[2]


# -- runtime ----------------------------------------------------------------------------------------------------------
class Ctx:
    def __init__(self, a):
        self.a = a
        self.cuda = a.device == "cuda"
        local = int(os.environ.get("LOCAL_RANK", "0"))
        if self.cuda:
            torch.cuda.set_device(local)
            self.dev = torch.device("cuda", local)
            dist.init_process_group(a.backend, device_id=self.dev)
        else:
            self.dev = torch.device("cpu")
            dist.init_process_group(a.backend)
        self.rank, self.world = dist.get_rank(), dist.get_world_size()
        self.host = dist.new_group(backend="gloo") if a.backend != "gloo" else None  # barriers + time reduction
        self.gemm_ms = None
        if self.cuda and a.contend:
            g = torch.Generator(device=self.dev).manual_seed(7 + self.rank)
            self.ga = torch.randn(a.contend, a.contend, device=self.dev, dtype=torch.float16, generator=g)
            self.gb = torch.randn_like(self.ga)
            self.gc = torch.empty_like(self.ga)
            self.side = torch.cuda.Stream()
            self.gemm_ms = self._gemm_alone()

    def barrier(self):
        dist.barrier(group=self.host) if self.host is not None else dist.barrier()

    def max_over_ranks(self, xs):
        t = torch.tensor(xs, dtype=torch.float64)
        dist.all_reduce(t, op=dist.ReduceOp.MAX, group=self.host)
        return t.tolist()

    def _gemm_alone(self):
        evs = [torch.cuda.Event(enable_timing=True) for _ in range(12)]
        with torch.cuda.stream(self.side):
            for i, e in enumerate(evs):
                if i:
                    torch.mm(self.ga, self.gb, out=self.gc)
                e.record()
        evs[-1].synchronize()
        return statistics.median(evs[i].elapsed_time(evs[i + 1]) for i in range(1, 11))

    def sync(self):
        if self.cuda:
            torch.cuda.current_stream().synchronize()


_RS = getattr(dist, "reduce_scatter_single", None) or dist.reduce_scatter_tensor  # as train/delta_z.py
_AG = getattr(dist, "all_gather_single", None) or dist.all_gather_into_tensor


def collective(op, out, inp):
    if op == "a2a":
        dist.all_to_all_single(out, inp)
    elif op == "ag":
        _AG(out, inp)
    else:
        _RS(out, inp)


def fill(op, inp, n, rank, world):
    """Deterministic inputs whose outputs are known exactly (checked once per variant)."""
    if op == "rs":
        inp.fill_(rank + 1)
        return
    ar = torch.arange(n, device=inp.device, dtype=torch.int32)
    if op == "ag":
        inp.copy_(((ar + 37 * rank) % 251).to(torch.uint8))
    else:
        for j in range(world):  # chunk j goes to peer j
            inp[j * n:(j + 1) * n].copy_(((ar + 7 * rank + 61 * j) % 251).to(torch.uint8))


def check(op, out, n, rank, world):
    if op == "rs":
        return bool((out == world * (world + 1) // 2).all())
    ar = torch.arange(n, device=out.device, dtype=torch.int32)
    for i in range(world):
        exp = (ar + 37 * i) % 251 if op == "ag" else (ar + 7 * i + 61 * rank) % 251
        if not torch.equal(out[i * n:(i + 1) * n], exp.to(torch.uint8)):
            return False
    return True


def run_block(ctx, op, sweep, group, variants):
    """variants: [dict(label, n, off_in, off_out, ...)] -> fills ms / ok / ptr fields in place (rank-0 view)."""
    a, world, dtype = ctx.a, ctx.world, (torch.float16 if op == "rs" else torch.uint8)
    for v in variants:
        ni, no = buffers(op, v["n"], world)
        v["_in"] = aligned_view(ni, dtype, v["off_in"], ctx.dev)
        v["_out"] = aligned_view(no, dtype, v["off_out"], ctx.dev)
        fill(op, v["_in"], v["n"], ctx.rank, world)
        v["_out"].zero_()
        v["ptr_mod256"] = [v["_in"].data_ptr() % 256, v["_out"].data_ptr() % 256]
    nv = len(variants)
    times = [[] for _ in range(nv)]
    covered = [[] for _ in range(nv)]
    est = [None] * nv
    for rep in range(a.warmup + a.reps):
        order = [(rep + k) % nv for k in range(nv)]
        ms = [0.0] * nv
        cov = [1.0] * nv
        for i in order:
            v = variants[i]
            ctx.sync()
            ctx.barrier()
            faulthandler.dump_traceback_later(a.call_timeout, exit=True)
            if ctx.cuda:
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                gend = None
                if ctx.gemm_ms:
                    k = 2 + math.ceil(2.0 * (est[i] or 5.0) / ctx.gemm_ms)
                    ref, gend = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    first = torch.cuda.Event()
                    with torch.cuda.stream(ctx.side):
                        ref.record()
                        torch.mm(ctx.ga, ctx.gb, out=ctx.gc)
                        first.record()
                        for _ in range(k - 1):
                            torch.mm(ctx.ga, ctx.gb, out=ctx.gc)
                        gend.record()
                    first.synchronize()  # the SMs are busy before the collective starts
                s.record()
                collective(op, v["_out"], v["_in"])
                e.record()
                e.synchronize()
                ms[i] = s.elapsed_time(e)
                if gend is not None:
                    gend.synchronize()
                    cov[i] = 1.0 if ref.elapsed_time(gend) >= ref.elapsed_time(e) else 0.0
            else:
                t0 = time.perf_counter()
                collective(op, v["_out"], v["_in"])
                ms[i] = (time.perf_counter() - t0) * 1e3
            faulthandler.cancel_dump_traceback_later()
            if rep == 0:
                v["ok"] = check(op, v["_out"], v["n"], ctx.rank, world)
        ms = ctx.max_over_ranks(ms)
        cov = ctx.max_over_ranks([-c for c in cov])  # min over ranks
        for i in range(nv):
            est[i] = ms[i] if est[i] is None else max(est[i], ms[i])
            if rep >= a.warmup:
                times[i].append(ms[i])
                covered[i].append(-cov[i])
    oks = ctx.max_over_ranks([0.0 if v["ok"] else 1.0 for v in variants])
    ptrs = [torch.tensor(v["ptr_mod256"], dtype=torch.int64) for v in variants]
    allp = [[torch.zeros(2, dtype=torch.int64) for _ in range(world)] for _ in variants]
    for i, p in enumerate(ptrs):
        dist.all_gather(allp[i], p, group=ctx.host)
    es = elem_size(op)
    for i, v in enumerate(variants):
        v.pop("_in")
        v.pop("_out")
        med = statistics.median(times[i])
        q1, q3 = iqr(times[i])
        v.update(ok=oks[i] == 0.0, ptr_mod256_by_rank=[x.tolist() for x in allp[i]], bytes=v["n"] * es,
                 ms=dict(median=med, q1=q1, q3=q3, min=min(times[i]), max=max(times[i])),
                 times_ms=[round(t, 4) for t in times[i]],
                 bus_GBps=(world - 1) * v["n"] * es / (med / 1e3) / 1e9 if med > 0 else None)
        v.pop("ptr_mod256")
        if ctx.gemm_ms:
            v["covered"] = statistics.mean(covered[i])
    if ctx.cuda:
        torch.cuda.empty_cache()


def plan(a, world):
    """Deterministic list of blocks (same on every rank): (op, sweep, group, real, real_pad, variants)."""
    blocks = []
    groups_f = [g for g in a.groups.split(",") if g] if a.groups else None
    sel = lambda name: groups_f is None or any(f in name for f in groups_f)  # noqa: E731
    for op in a.ops.split(","):
        es = elem_size(op)
        unit = 256 // es  # elements per 256 B
        sc = lambda x: max(int(x * a.scale) // unit, 1) * unit + x % unit  # noqa: E731 - scaled, residue kept
        rnd = [(f"{m}MB", sc(m * MB // es), None) for m in ROUND_MB]
        real = [(n, sc(r), sc(p)) for n, r, p in real_groups(op)]
        if "size" in a.sweeps:
            res = [int(x) for x in a.residues.split(",")] if a.residues else \
                list(RS_RESIDUES if op == "rs" else RESIDUES) + (list(A2A_EXTRA) if op == "a2a" else [])
            for name, r, p in real + rnd:
                if not sel(name):
                    continue
                p = r if p is None else p
                base, vs = size_variants(op, r, p, res)
                if a.no_real:
                    vs = [x for x in vs if not x[0].startswith("real")]
                blocks.append((op, "size", name, r, p,
                               [dict(label=lb, n=n, residue_bytes=(n * es) % 256, off_in=0, off_out=0)
                                for lb, n in vs]))
        if "offset" in a.sweeps:
            offs = [int(x) for x in a.offsets.split(",")]
            pick = {"a2a": ("774M_block", "8MB"), "ag": ("350M_unit0", "774M_unit1", "8MB"),
                    "rs": ("774M_block", "8MB")}[op]
            for name, r, p in real + rnd:
                if name not in pick or not sel(name):
                    continue
                n = (p if p is not None else r) // (256 // es) * (256 // es)
                offs_el = offs if op != "rs" else sorted({max(o // 2, 0) for o in offs} | {0})
                vs = offset_variants([o for o in offs_el if o])
                blocks.append((op, "offset", name, r, p,
                               [dict(label=lb, n=n, offset=o, offset_bytes=o * es, where=w,
                                     off_in=o if w in ("both", "in") else 0,
                                     off_out=o if w in ("both", "out") else 0) for lb, o, w in vs]))
    return blocks


def write_md(path, res):
    L = [f"# nccl_align {res['tag']}", "",
         f"host {res['meta'].get('hostname')}, job {res['meta'].get('slurm_job_id')}, commit "
         f"{res['meta'].get('synced_commit')}, torch {res['meta'].get('torch')}, NCCL {res['meta'].get('nccl')}, "
         f"world {res['world']}, reps {res['args']['reps']} (+{res['args']['warmup']} warmup), max over ranks, "
         f"contend {res['args']['contend'] or 'off'}" + (f" (GEMM {res['gemm_ms']:.2f} ms)" if res.get("gemm_ms") else ""),
         "", "ms = one collective call (CUDA events), median [IQR]; x = median / the block's aligned reference "
         "(r0 or o0); bus GB/s = (world-1) x chunk bytes / median. ok = exact output check.", ""]
    for b in res["blocks"]:
        L += [f"## {b['op']} {b['sweep']} {b['group']} (real chunk {b['real']}, padded {b['real_pad']}; "
              f"{'bytes' if b['op'] != 'rs' else 'fp16 elements'})", "",
              "| variant | chunk bytes | bytes mod 16 | start mod 256 in/out | ms median [IQR] | x | bus GB/s | ok |"
              + (" covered |" if "covered" in b["variants"][0] else ""),
              "|---|---:|---:|---|---:|---:|---:|---|" + ("---:|" if "covered" in b["variants"][0] else "")]
        ref = next((v for v in b["variants"] if v["label"] in ("r0", "o0")), b["variants"][0])
        for v in b["variants"]:
            m = v["ms"]
            p = v["ptr_mod256_by_rank"]
            pp = f"{p[0][0]}/{p[0][1]}" + ("" if all(x == p[0] for x in p) else " (varies)")
            L.append(f"| {v['label']} | {v['bytes']} | {v['bytes'] % 16} | {pp} | {m['median']:.3f} "
                     f"[{m['q1']:.3f}, {m['q3']:.3f}] | {m['median'] / ref['ms']['median']:.2f} | "
                     f"{v['bus_GBps']:.2f} | {'yes' if v['ok'] else 'NO'} |"
                     + (f" {v['covered']:.2f} |" if "covered" in v else ""))
        L.append("")
    with open(path, "w", newline="\n") as f:
        f.write("\n".join(L))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", required=True)
    p.add_argument("--tag", default="idle")
    p.add_argument("--ops", default="a2a,ag,rs")
    p.add_argument("--sweeps", default="size,offset")
    p.add_argument("--groups", default=None, help="comma list of substrings of block names to keep")
    p.add_argument("--residues", default=None, help="size sweep residues (elements); default per op")
    p.add_argument("--no-real", action="store_true", help="size sweep: drop the real / real_pad rows")
    p.add_argument("--offsets", default=",".join(map(str, OFFSETS)), help="bytes (rs: halved to elements)")
    p.add_argument("--reps", type=int, default=25)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--contend", type=int, default=0, help="GEMM dim on a side stream during every call (0 = idle)")
    p.add_argument("--call-timeout", type=float, default=60.0)
    p.add_argument("--backend", default="nccl")
    p.add_argument("--device", default="cuda")
    p.add_argument("--scale", type=float, default=1.0, help="multiply sizes (CPU dry runs)")
    a = p.parse_args(argv)
    ctx = Ctx(a)
    blocks = plan(a, ctx.world)
    res = {"kind": "nccl_align", "tag": a.tag, "world": ctx.world, "args": vars(a),
           "gemm_ms": ctx.gemm_ms, "sizes": {m: dz_sizes(m) for m in ("350M", "774M")},
           "blocks": []}
    if ctx.rank == 0:
        from env.meta import collect_meta
        res["meta"] = collect_meta()
        os.makedirs(a.out_dir, exist_ok=True)
    out = os.path.join(a.out_dir, f"align_{a.tag}.json")
    for op, sweep, group, real, real_pad, vs in blocks:
        t0 = time.time()
        run_block(ctx, op, sweep, group, vs)
        if ctx.rank == 0:
            res["blocks"].append(dict(op=op, sweep=sweep, group=group, real=real, real_pad=real_pad, variants=vs))
            ref = vs[0]["ms"]["median"]
            print(f"[align] {op:3s} {sweep:6s} {group:14s} " + " ".join(
                f"{v['label']}={v['ms']['median'] / ref:.2f}{'' if v['ok'] else '!'}" for v in vs)
                + f"  (ref {ref:.3f} ms, {time.time() - t0:.1f}s)", flush=True)
            with open(out, "w", newline="\n") as f:
                json.dump(res, f, separators=(",", ":"))
            write_md(os.path.join(a.out_dir, f"align_{a.tag}.md"), res)  # every block: a timeout keeps the table
    dist.barrier(group=ctx.host) if ctx.host is not None else dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
