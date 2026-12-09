"""Split-transport benchmark: split one bucket between NCCL and an SM-free route.

    torchrun --standalone --nproc_per_node=4 bench/split_transport.py --out DIR [--sizes 25,64,150] [--dtype fp32]
        [--routes 'ce_staged_ch4,cpu_reduce_pipe_t16_ch2'] [--fractions 1.0,0.85,0.7,0.55,0.4,0.0] [--contended]

The first f of the bucket's elements (the "head", split point rounded to 256 B) is all-reduced by NCCL (default
group) on its own stream; the rest (the "tail") by route R from the bench/routes.py registry, at the same time.
Question: is the host-link bandwidth of the two paths additive, i.e. is some 0 < f < 1 faster than NCCL alone?

Per (size, R, 0 < f < 1) three variants of one SplitRoute, interleaved rep by rep (rotating order, so slow drift
hits all three alike):
    both   head via NCCL and tail via R at once       -> the number that matters
    head   NCCL on the head alone (same element count) -> overlap efficiency = max(head, tail) / both
    tail   R on the tail alone
f = 1.0 is NCCL alone on the whole bucket (measured once per size, row route 'nccl_default'), f = 0.0 is R alone.

Timing: per rep torch.cuda.synchronize + gloo barrier, CUDA events on
ctx.main around run() (main waits for the NCCL stream and every stream of R), max over ranks; also host wall time
from just before the start event to after the end event's synchronize (max over ranks), and, for 'both', the time
from the start event to each part's own completion event. Warmup discarded; median and [min, max] over --reps.
Numerics on every rep (warmup included), outside the timed region: normwise relative error of the head and of the
tail separately against NCCL all_reduce of the whole input (separately, so a broken tail is not diluted by a
correct head), tolerance routes.TOL (1e-6 fp32, 1e-3 fp16). A failing config is marked numerics.ok = false and kept.

--contended: the same variants under the bench/contention.py GEMM loop (8192^2 fp16 on its own stream per GPU),
--contend-fractions (default 1.0,0.7,0.0), 'both' only; route slowdown vs this pass's own uncontended run and the
GEMM slowdown (contention.contended).

Output: DIR/split_<tag>.json (env.meta.collect_meta() embedded, rewritten after every size). Not named routes_*
so it is not mixed up with the route results.
"""
import argparse
import json
import os
import statistics
import sys
import time

import torch
import torch.distributed as dist

from bench import routes as R

PARTS = ("both", "head", "tail")
NCCL_LABEL = "nccl_default"  # f = 1.0 row: NCCL on the default group, the baseline route


# ======================================================================== pure logic (unit-tested on CPU)

def split_point(n, f, es):
    """Number of head elements for fraction f: a multiple of ALIGN_BYTES / es (keeps the tail 256 B aligned),
    f >= 1 -> n and f <= 0 -> 0 exactly."""
    if f >= 1.0:
        return n
    if f <= 0.0:
        return 0
    align = R.ALIGN_BYTES // es
    return min(n, max(0, int(round(f * n / align)) * align))


def rotate(seq, i):
    i %= len(seq)
    return list(seq[i:]) + list(seq[:i])


def stats_or_none(xs):
    xs = [x for x in xs if x is not None]
    return R.stats(xs) if xs else None


# ======================================================================== the split route

class SplitRoute(R.Route):
    """Head [0, nh) via NCCL all_reduce on its own stream, tail [nh, n) via `inner` (an already constructed
    registry route; its lifecycle close() stays with the caller, setup/teardown are driven from here).
    `parts` selects what run() does: 'both', 'head' or 'tail'. Head and tail are separate device tensors (DDP
    would use views of one flat bucket; same bytes on the links)."""
    kind = "allreduce"
    mode = "conc"

    def __init__(self, ctx, inner, f, head_group=None):
        super().__init__(ctx, inner=type(inner).__name__ if inner is not None else None,
                         inner_params=inner.params if inner is not None else None, f=f)
        self.inner, self.f_req, self.head_group = inner, f, head_group
        self.parts = "both"
        self.s_head = torch.cuda.Stream()
        self.ev_head, self.ev_tail = R._ev(), R._ev()

    def setup(self, n, dtype):
        self.n, self.dtype, self.es = n, dtype, torch.finfo(dtype).bits // 8
        self.nh = split_point(n, self.f_req, self.es)
        if self.nh < n and self.inner is None:
            raise ValueError(f"f={self.f_req} leaves a tail but no inner route was given")
        self.f = self.nh / n
        self.head = torch.empty(self.nh, dtype=dtype, device=self.ctx.dev) if self.nh else None
        if self.nh < n:
            self.inner.setup(n - self.nh, dtype)

    @property
    def has_head(self):
        return self.nh > 0

    @property
    def has_tail(self):
        return self.nh < self.n

    def reset(self, x):
        if self.has_head:
            self.head.copy_(x[:self.nh])
        if self.has_tail:
            self.inner.reset(x[self.nh:])

    def run(self):
        """Enqueue order matters: R's run() blocks the host (flag spins for ce_staged / cpu_pipe), so the NCCL head
        is enqueued first (non-blocking) and progresses on the GPU + NCCL proxy thread while R's host loop runs."""
        main = torch.cuda.current_stream()
        do_head = self.has_head and self.parts in ("both", "head")
        do_tail = self.has_tail and self.parts in ("both", "tail")
        if do_head:
            self.s_head.wait_stream(main)
            with torch.cuda.stream(self.s_head):
                dist.all_reduce(self.head, group=self.head_group)
                self.ev_head.record(self.s_head)
        if do_tail:
            self.inner.run()             # on main; returns with main waiting for all of R's streams
            self.ev_tail.record(main)
        if do_head:
            main.wait_stream(self.s_head)
        self._ran = (do_head, do_tail)

    def part_ms(self, start):
        """ms from `start` to the head's / tail's completion event in the last run (None if that part did not run)."""
        do_head, do_tail = self._ran
        return (start.elapsed_time(self.ev_head) if do_head else None,
                start.elapsed_time(self.ev_tail) if do_tail else None)

    def output(self):
        segs = ([self.head] if self.has_head else []) + ([self.inner.output()] if self.has_tail else [])
        return torch.cat(segs)

    def seg_errs(self, ref):
        """(head err, tail err) of the parts that ran last, vs the whole-bucket reference; None for parts not run."""
        do_head, do_tail = self._ran
        eh = R.rel_err(self.head, ref[:self.nh]) if do_head else None
        et = R.rel_err(self.inner.output(), ref[self.nh:]) if do_tail else None
        return eh, et

    def phases(self):
        return None

    def teardown(self):
        torch.cuda.synchronize()
        if self.has_tail:
            self.inner.teardown()
        self.head = None


# ======================================================================== measurement

def run_timed(ctx, sp, x):
    """One synchronised run of sp (its current `parts`). Returns this rank's dict of times (ms)."""
    sp.reset(x)
    torch.cuda.synchronize()
    ctx.barrier()
    s, e = R._ev(), R._ev()
    t0 = time.perf_counter()
    with torch.cuda.stream(ctx.main):
        s.record()
        sp.run()
        e.record()
    e.synchronize()
    host = (time.perf_counter() - t0) * 1e3
    h, t = sp.part_ms(s)
    return {"cuda_ms": s.elapsed_time(e), "host_ms": host, "head_ms": h, "tail_ms": t}


def measure(ctx, sp, x, ref, parts, reps, warmup, tol):
    """Interleaved timed reps of every variant in `parts`; numerics on every rep. Returns {part: summary}."""
    acc = {p: {"cuda": [], "host": [], "head": [], "tail": [], "ranks": [], "eh": [], "et": []} for p in parts}
    for i in range(warmup + reps):
        for p in rotate(parts, i):
            sp.parts = p
            mine = run_timed(ctx, sp, x)
            torch.cuda.synchronize()
            mine["errs"] = sp.seg_errs(ref)
            allr = ctx.gather(mine)
            a = acc[p]
            a["eh"] += [d["errs"][0] for d in allr if d["errs"][0] is not None]
            a["et"] += [d["errs"][1] for d in allr if d["errs"][1] is not None]
            if i < warmup:
                continue
            a["ranks"].append([d["cuda_ms"] for d in allr])
            a["cuda"].append(max(d["cuda_ms"] for d in allr))
            a["host"].append(max(d["host_ms"] for d in allr))
            hs = [d["head_ms"] for d in allr if d["head_ms"] is not None]
            ts = [d["tail_ms"] for d in allr if d["tail_ms"] is not None]
            a["head"].append(max(hs) if hs else None)
            a["tail"].append(max(ts) if ts else None)
    out = {}
    for p, a in acc.items():
        eh = max(a["eh"]) if a["eh"] else None
        et = max(a["et"]) if a["et"] else None
        ok = all(v is None or v <= tol for v in (eh, et))
        out[p] = {"rep_max_ms": a["cuda"], "rep_per_rank_ms": a["ranks"], **R.stats(a["cuda"]),
                  "host_ms": R.stats(a["host"]), "host_rep_max_ms": a["host"],
                  "head_done_ms": stats_or_none(a["head"]) if p == "both" else None,
                  "tail_done_ms": stats_or_none(a["tail"]) if p == "both" else None,
                  "numerics": {"metric": "normwise rel err vs NCCL all_reduce of the whole bucket, head and tail "
                                         "separately, every rep incl. warmup, max over ranks and reps",
                               "head_err": eh, "tail_err": et, "tol": tol, "ok": ok}}
    return out


def row_for(sp, label, part, size_bytes, dtype_name, numa, res, reps, warmup):
    """One JSON row. Bandwidth: algbw over the bytes this variant reduces (whole bucket for 'both')."""
    nb = {"both": sp.n, "head": sp.nh, "tail": sp.n - sp.nh}[part] * sp.es
    row = {"route": label, "inner": label if label != NCCL_LABEL else None, "part": part, "f_req": sp.f_req,
           "f": sp.f, "n": sp.n, "nh": sp.nh, "es": sp.es, "size_bytes": size_bytes, "size_mb": size_bytes / R.MB,
           "part_bytes": nb, "dtype": dtype_name, "numa": numa, "reps": reps, "warmup": warmup, **res}
    row["algbw_GBps"] = nb / (row["median_ms"] / 1e3) / 1e9
    w = len(res["rep_per_rank_ms"][0])
    row["busbw_GBps"] = row["algbw_GBps"] * 2 * (w - 1) / w
    return row


def run_size(ctx, args, inners, mb, dtype_name, doc, log=print):
    """All fractions x inner routes at one size. Appends rows to doc['results']."""
    dtype = R.DTYPES[dtype_name]
    es = torch.finfo(dtype).bits // 8
    size_bytes = int(mb * R.MB)
    n = size_bytes // es
    x = R.make_input(ctx, n, dtype, args.seed)
    ref = R.nccl_reference(x)
    tol = R.TOL[dtype_name]
    fracs = R.parse_list(args.fractions)
    jobs = []  # (label, inner, f, parts)
    if any(f >= 1.0 for f in fracs):
        jobs.append((NCCL_LABEL, None, 1.0, ("both",)))
    for name, inner in inners:
        for f in fracs:
            if f >= 1.0:
                continue
            jobs.append((name, inner, f, ("both",) if f <= 0.0 else PARTS))
    for label, inner, f, parts in jobs:
        sp = SplitRoute(ctx, inner, f, head_group=args.head_group)
        sp.setup(n, dtype)
        pages = R.placement(ctx, inner) if sp.has_tail else (None, True)
        res = measure(ctx, sp, x, ref, parts, args.reps, args.warmup, tol)
        for p in parts:
            row = row_for(sp, label, p, size_bytes, dtype_name, args.numa, res[p], args.reps, args.warmup)
            row["placement"], row["placement_ok"] = pages
            doc["results"].append(row)
            if ctx.rank == 0:
                flag = "" if row["numerics"]["ok"] else "  NUMERICS FAIL"
                log(f"[split] {label:26s} {mb:6g} MB {dtype_name} f={sp.f:.3f} {p:4s} {row['median_ms']:8.3f} ms "
                    f"[{row['min_ms']:.3f}, {row['max_ms']:.3f}] {row['algbw_GBps']:6.2f} GB/s{flag}")
        sp.teardown()
    del x, ref
    torch.cuda.empty_cache()


def run_contended(ctx, args, inners, mb, dtype_name, doc, gemm, g_alone, log=print):
    """'both' variant for --contend-fractions under the GEMM loop (bench/contention.contended)."""
    from bench import contention as C
    dtype = R.DTYPES[dtype_name]
    es = torch.finfo(dtype).bits // 8
    size_bytes = int(mb * R.MB)
    n = size_bytes // es
    x = R.make_input(ctx, n, dtype, args.seed)
    ref = R.nccl_reference(x)
    zeros = torch.zeros_like(x)
    fracs = R.parse_list(args.contend_fractions)
    jobs = ([(NCCL_LABEL, None, 1.0)] if any(f >= 1.0 for f in fracs) else []) + \
           [(name, inner, f) for name, inner in inners for f in fracs if f < 1.0]
    g_med = statistics.median(g_alone)
    for label, inner, f in jobs:
        sp = SplitRoute(ctx, inner, f, head_group=args.head_group)
        sp.setup(n, dtype)
        alone = measure(ctx, sp, x, ref, ("both",), args.reps, args.warmup, R.TOL[dtype_name])["both"]
        per_rank = C.contended(ctx, sp, zeros, gemm, g_med, alone["median_ms"], args)
        sp.teardown()
        rep_in = [max(d["all_route_ms"][i] for d in per_rank) for i in range(len(per_rank[0]["inside"]))
                  if all(d["inside"][i] for d in per_rank)]
        g_ms = [d["gemm_ms_contended"] for d in per_rank]
        row = {"route": label, "inner": label if label != NCCL_LABEL else None, "part": "both", "f_req": f,
               "f": sp.f, "n": n, "nh": sp.nh, "size_bytes": size_bytes, "size_mb": mb, "dtype": dtype_name,
               "numa": args.numa, "alone": {k: alone[k] for k in ("median_ms", "min_ms", "max_ms")},
               "numerics": alone["numerics"],
               "contended_per_rank": [{k: v for k, v in d.items() if k not in ("all_route_ms", "inside")}
                                      for d in per_rank]}
        if rep_in and all(g is not None for g in g_ms):
            gs = [g / a for g, a in zip(g_ms, g_alone)]
            duty = statistics.mean(d["duty"] for d in per_rank)
            row.update({"route_ms_contended": statistics.median(rep_in), "route_ms_contended_range":
                        [min(rep_in), max(rep_in)], "route_reps_inside": len(rep_in),
                        "route_slowdown": statistics.median(rep_in) / alone["median_ms"],
                        "gemm_slowdown_per_rank": gs, "gemm_slowdown": statistics.mean(gs), "duty": duty,
                        "gemm_slowdown_active": 1 + (statistics.mean(gs) - 1) / max(duty, 1e-3)})
        else:
            row["warning"] = "insufficient overlap between GEMM loop and route reps; raise --min-gemms"
        doc["contended"].append(row)
        if ctx.rank == 0:
            msg = (f"route {row['route_ms_contended']:.3f} ms (x{row['route_slowdown']:.3f}) gemm "
                   f"x{row['gemm_slowdown']:.3f} (active x{row['gemm_slowdown_active']:.3f})"
                   if "route_slowdown" in row else row["warning"])
            log(f"[split] contended {label:26s} {mb:6g} MB f={sp.f:.3f} alone {alone['median_ms']:.3f} ms  {msg}")
    del x, ref, zeros
    torch.cuda.empty_cache()


def build_inners(ctx, args):
    registry = R.build_registry(args, ctx.sm_count, ctx.allowed_cpus)
    names = R.select(registry, args.routes, args.skip)
    missing = [p for p in args.routes.split(",") if p and not R.select(registry, p)]
    out = []
    for name in names:
        cls, params = registry[name]
        if cls not in (R.CeStagedRoute, R.CpuReduceRoute, R.CpuReducePipelinedRoute, R.NcclRoute):
            raise ValueError(f"{name}: split tail must be an all-reduce route, got {cls.__name__}")
        if cls is R.NcclRoute and not params.get("max_ctas") and not params.get("min_ctas"):
            raise ValueError(f"{name}: a NCCL tail needs its own communicator (use e.g. nccl_ctas32)")
        out.append((name, cls(ctx, **params)))
    return out, missing


def new_doc(ctx, args, extra_env=None):
    from env.meta import collect_meta
    return {"meta": collect_meta() if ctx.rank == 0 else None, "args": vars(args),
            "env": {"numa_per_rank": ctx.gather(ctx.numa_info), "sm_count": ctx.sm_count,
                    "allowed_cpus": ctx.allowed_cpus, "gpu": torch.cuda.get_device_name(ctx.dev),
                    "nccl_env": {k: v for k, v in sorted(os.environ.items()) if k.startswith("NCCL_")},
                    **(extra_env or {})},
            "protocol": "per rep: sync + gloo barrier, CUDA events on main around run(), max over ranks; "
                        "variants interleaved rep by rep; warmup discarded",
            "results": [], "contended": [], "skipped": []}


def write_doc(out, tag, doc):
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"split_{tag}.json"), "w", newline="\n") as f:
        json.dump(doc, f, separators=(",", ":"), default=str)  # compact: copy_back only takes files < 5 MB


def run_pass(ctx, args, log=print):
    """Everything one torchrun does (also driven directly by the tests on a gloo context)."""
    inners, missing = build_inners(ctx, args)
    doc = new_doc(ctx, args)
    doc["skipped"] += [f"route pattern '{p}' matched nothing (CPU count {ctx.allowed_cpus}?)" for p in missing]
    tag = args.tag or (f"contended_{args.dtype}" if args.contended else args.dtype)
    if args.contended:
        from bench import contention as C
        gemm = C.Gemm(ctx, args.gemm_dim)
        gemm.alone_ms(3)
        g_alone = ctx.gather(gemm.alone_ms(args.gemm_alone))
        doc["gemm"] = {"dim": args.gemm_dim, "dtype": "fp16", "alone_ms_per_rank": g_alone,
                       "tflops_alone": gemm.flop / statistics.median(g_alone) / 1e9}
    for mb in R.parse_list(args.sizes):
        if args.contended:
            run_contended(ctx, args, inners, mb, args.dtype, doc, gemm, g_alone, log)
        else:
            run_size(ctx, args, inners, mb, args.dtype, doc, log)
        if ctx.rank == 0:
            write_doc(args.out, tag, doc)  # after every size: a timeout keeps what finished
    for _, inner in inners:
        inner.close()
    ctx.barrier()
    return doc


def add_args(p):
    R.add_common_args(p)
    p.set_defaults(routes="ce_staged_ch4,cpu_reduce_pipe_t16_ch2", sizes="25,64,150", reps=10, warmup=3)
    p.add_argument("--fractions", default="1.0,0.85,0.7,0.55,0.4,0.0", help="NCCL share f of the bucket's elements")
    p.add_argument("--contended", action="store_true", help="run the 'both' variant under the GEMM loop instead")
    p.add_argument("--contend-fractions", default="1.0,0.7,0.0")
    p.add_argument("--gemm-dim", type=int, default=8192)
    p.add_argument("--gemm-alone", type=int, default=20)
    p.add_argument("--min-gemms", type=int, default=10)
    p.add_argument("--gap-ms", type=float, default=0.3)
    p.add_argument("--max-reps", type=int, default=400)
    return p


def main(argv=None):
    args = add_args(argparse.ArgumentParser(description=__doc__.split("\n")[0])).parse_args(argv)
    args.head_group = None
    ctx = R.init(args)
    if args.list:
        if ctx.rank == 0:
            print("\n".join(n for n, _ in build_inners(ctx, args)[0]))
        dist.destroy_process_group()
        return
    run_pass(ctx, args, log=lambda s: print(s, flush=True))
    dist.destroy_process_group()


if __name__ == "__main__":
    sys.exit(main())
