"""Feasibility benchmark for a fused dW send: CUTLASS epilogue stores straight into mapped host memory.

    torchrun --standalone --nproc_per_node=4 matmul/bench_epilogue.py --out x.json
    python matmul/bench_epilogue.py --phases 1,2 --out x.json    # one GPU; timings are meaningless

Shapes are the 350M dW list from bench/fused_gemm.py: 24 layers x (qkv, proj, fc, fc_proj),
d=1024, dW = dY^T @ X, fp16 in / fp32 acc / fp16 out. Default tokens/GPU = 2048.

Phases (each has a watchdog so a hung spin or collective cannot stick the job):
  1. CUTLASS -> HBM vs torch.mm. Go if CUTLASS <= 1.3x torch.mm.
  2. CUTLASS -> mapped host. Go if wall <= 1.15 * (bytes / 13 GB/s), the copy-engine floor.
  3. Flag ping-pong, 1000 iters/rep, between rank pairs. A host thread polls cudaEventQuery and
     release-stores a sequence flag in a /dev/shm file; the consumer CPU spins (5 s timeout).
  4. One 350M MLP layer under a side-stream GEMM on all GPUs:
       (a)  torch.mm + NCCL all_reduce of fp16 dW
       (a') torch.mm + NCCL reduce_scatter
       (b)  CUTLASS epilogue -> shared mapped host + flag + each rank sums its shard
     Go if (b) is at least 10% faster than (a').

3 warmup, 10 reps, max over ranks, median [min, max]. JSON carries env/meta.py provenance.
"""
import argparse
import ctypes
import datetime
import json
import mmap
import os
import statistics
import sys
import threading
import time

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

D350 = 1024
COPY_FLOOR_GBPS = 13.0
FLAG_SLOT = 64
FLAG_TIMEOUT_MS = 5000


def mlp_shapes(layers):
    one = [(3 * D350, D350), (D350, D350), (4 * D350, D350), (D350, 4 * D350)]
    return one * layers


def page_up(n, page=4096):
    return (n + page - 1) & ~(page - 1)


def rel_err(got, ref):
    g = got.detach().float().reshape(-1)
    r = ref.detach().float().reshape(-1)
    if g.device != r.device:
        g = g.to(r.device)
    return ((g - r).norm() / r.norm().clamp(min=1e-6)).item()


def stats(samples):
    return {"ms_median": statistics.median(samples), "ms_min": min(samples), "ms_max": max(samples),
            "reps": samples}


def write_json(path, payload):
    if not path:
        return
    tmp = path + ".tmp"
    with open(tmp, "w", newline="\n") as f:
        json.dump(payload, f, indent=1)
        f.write("\n")
    os.replace(tmp, path)


class Deadline:
    """Kill the process if the block is still running. Releases only if the body returns."""

    def __init__(self, seconds, what, state, out_path, rank):
        self.seconds, self.what = seconds, what
        self.state, self.out_path, self.rank = state, out_path, rank
        self.timer = None

    def __enter__(self):
        def kill():
            msg = f"TIMEOUT {self.what} after {self.seconds}s"
            print(f"[epilogue] {msg}", flush=True)
            self.state["aborted"] = msg
            self.state.setdefault("phases", {})[self.what] = {"error": msg, "go": False}
            if self.rank == 0:
                write_json(self.out_path, self.state)
            os._exit(124)

        self.timer = threading.Timer(self.seconds, kill)
        self.timer.daemon = True
        self.timer.start()
        return self

    def __exit__(self, *exc):
        if self.timer is not None:
            self.timer.cancel()
        return False


def init_dist():
    use = int(os.environ.get("WORLD_SIZE", "1")) > 1 or "LOCAL_RANK" in os.environ
    if not use:
        if not torch.cuda.is_available():
            raise SystemExit("no CUDA device")
        torch.cuda.set_device(0)
        return 0, 1, 0
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local),
                            timeout=datetime.timedelta(seconds=180))
    return dist.get_rank(), dist.get_world_size(), local


def barrier():
    if dist.is_initialized():
        dist.barrier()


def max_over_ranks(ms, dev):
    if not dist.is_initialized():
        return float(ms)
    t = torch.tensor([ms], device=dev)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return float(t.item())


def make_inputs(shapes, tokens, dev, rank):
    g = torch.Generator(device=dev).manual_seed(1000 + rank)
    ins = []
    for m, n in shapes:
        dy = (torch.randn(tokens, m, device=dev, dtype=torch.float16, generator=g) * 0.1).contiguous()
        x = (torch.randn(tokens, n, device=dev, dtype=torch.float16, generator=g) * 0.1).contiguous()
        ins.append((dy, x))
    offs, numel = [], 0
    for m, n in shapes:
        offs.append(numel)
        numel += m * n
    return ins, offs, numel


class CpuMmap:
    """MAP_SHARED file, CPU address only. Flags stay off the GPU so the spin is a normal atomic."""

    def __init__(self, path, nbytes):
        self.path, self.nbytes = path, nbytes
        self.fd = os.open(path, os.O_RDWR)
        self.mm = mmap.mmap(self.fd, nbytes, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        self.addr = ctypes.addressof(ctypes.c_char.from_buffer(self.mm))
        self._closed = False

    def close(self, unlink=False):
        if self._closed:
            return
        self._closed = True
        self.mm.close()
        os.close(self.fd)
        if unlink:
            try:
                os.remove(self.path)
            except OSError:
                pass


def open_shared(path, nbytes, rank, register):
    """Rank 0 creates the file; every rank mmaps it. register=True cudaHostRegisters for a GEMM epilogue."""
    from matmul.ext import MappedShm

    if rank == 0:
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
        os.ftruncate(fd, nbytes)
        os.close(fd)
    barrier()
    t0 = time.perf_counter()
    while not os.path.exists(path):
        if time.perf_counter() - t0 > 30:
            raise TimeoutError(f"shared file {path} was not created")
        time.sleep(0.02)
    shm = MappedShm(path, nbytes, create=False) if register else CpuMmap(path, nbytes)
    barrier()
    if rank == 0:
        try:
            os.remove(path)  # mapping holds the inode
        except OSError:
            pass
    return shm


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--phases", default="1,2,3,4")
    p.add_argument("--tokens", type=int, default=2048)
    p.add_argument("--layers", type=int, default=24)
    p.add_argument("--reps", type=int, default=10)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--ping-iters", type=int, default=1000)
    p.add_argument("--floor-gbps", type=float, default=COPY_FLOOR_GBPS)
    p.add_argument("--gemm-dim", type=int, default=4096, help="side-stream GEMM load")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)

    rank, world, local = init_dist()
    dev = torch.device("cuda", local)
    phases = [s.strip() for s in a.phases.split(",") if s.strip()]
    from env.meta import collect_meta
    from matmul.ext import alloc_mapped, build, cutlass_tag, dw_gemm

    state = {"kind": "dw_epilogue", "model": "350M", "d": D350, "tokens": a.tokens, "layers": a.layers,
             "world": world, "phases_requested": phases, "phases": {}}
    if rank == 0:
        state["meta"] = collect_meta()

    try:
        with Deadline(20 * 60, "build", state, a.out, rank):
            ex = build(rank, dist.group.WORLD if dist.is_initialized() else None)
        state["backend"] = ex.backend()
        state["cutlass_tag"] = cutlass_tag()
    except Exception as e:
        state["phases"]["build"] = {"error": f"{type(e).__name__}: {e}", "go": False}
        state["go"] = False
        if rank == 0:
            print(f"[epilogue] build failed: {e}", flush=True)
            write_json(a.out, state)
        if dist.is_initialized():
            dist.destroy_process_group()
        return 1

    shapes = mlp_shapes(a.layers)
    token = os.environ.get("SLURM_JOB_ID") or os.environ.get("MASTER_PORT") or str(os.getppid())
    seq = 0
    shm_holders = []
    try:
        ins, offs, numel = make_inputs(shapes, a.tokens, dev, rank)
    except Exception as e:
        state["phases"]["inputs"] = {"error": f"{type(e).__name__}: {e}", "go": False}
        state["go"] = False
        if rank == 0:
            print(f"[epilogue] inputs failed: {e}", flush=True)
            write_json(a.out, state)
        if dist.is_initialized():
            dist.destroy_process_group()
        return 1
    nbytes = numel * 2
    state["n_gemms"] = len(shapes)
    state["bytes_out_per_gpu"] = nbytes

    def measure(fn, under_load=None):
        samples = []
        for it in range(a.warmup + a.reps):
            barrier()
            torch.cuda.synchronize()
            if under_load is None:
                s, e = torch.cuda.Event(True), torch.cuda.Event(True)
                s.record()
                fn()
                e.record()
                e.synchronize()
                ms = s.elapsed_time(e)
            else:
                ms = under_load(fn)
            ms = max_over_ranks(ms, dev)
            if it >= a.warmup:
                samples.append(ms)
        return stats(samples)

    def max_gemm_err(run, read):
        """One untimed pass. read(j, M, N) -> tensor comparable to torch.mm(dY^T, X)."""
        run()
        torch.cuda.synchronize()
        err = 0.0
        for j, (dy, x) in enumerate(ins):
            ref = torch.mm(dy.t(), x)
            m, n = shapes[j]
            err = max(err, rel_err(read(j, m, n), ref))
            del ref
        return err

    try:
        if "1" in phases:
            with Deadline(180, "1", state, a.out, rank):
                outs = [torch.empty(m, n, device=dev, dtype=torch.float16) for m, n in shapes]

                def run_torch():
                    for (dy, x), w in zip(ins, outs):
                        torch.mm(dy.t(), x, out=w)

                def run_cutlass():
                    for (dy, x), w in zip(ins, outs):
                        dw_gemm(dy, x, w, beta=0.0)

                err = max_gemm_err(run_cutlass, lambda j, m, n: outs[j])
                torch_s = measure(run_torch)
                cut_s = measure(run_cutlass)
                ratio = cut_s["ms_median"] / max(torch_s["ms_median"], 1e-9)
                go = ratio <= 1.3 and err <= 1e-2
                state["phases"]["1"] = {"torch_mm": torch_s, "cutlass_hbm": cut_s, "ratio": ratio,
                                        "rel_err": err, "go": go,
                                        "gate": "cutlass <= 1.3x torch.mm and rel_err <= 1e-2"}
                if rank == 0:
                    print(f"[epilogue] phase1 torch.mm {torch_s['ms_median']:.2f} ms "
                          f"[{torch_s['ms_min']:.2f}, {torch_s['ms_max']:.2f}]  "
                          f"cutlass {cut_s['ms_median']:.2f} ms "
                          f"[{cut_s['ms_min']:.2f}, {cut_s['ms_max']:.2f}]  "
                          f"ratio {ratio:.3f}  rel {err:.2e}  go {go}", flush=True)
                del outs

        if "2" in phases:
            with Deadline(180, "2", state, a.out, rank):
                cpu, dptr = alloc_mapped(numel)
                if rank == 0:
                    cpu.zero_()
                torch.cuda.synchronize()

                def run_host():
                    for j, (dy, x) in enumerate(ins):
                        dw_gemm(dy, x, dptr + offs[j] * 2, beta=0.0)

                def read_host(j, m, n):
                    return cpu[offs[j]:offs[j] + m * n].view(m, n)

                err = max_gemm_err(run_host, read_host)
                host_s = measure(run_host)
                floor_ms = (nbytes / (a.floor_gbps * 1e9)) * 1e3
                limit_ms = 1.15 * floor_ms
                gbps = (nbytes / 1e9) / (host_s["ms_median"] / 1e3)
                go = host_s["ms_median"] <= limit_ms and err <= 1e-2
                state["phases"]["2"] = {"cutlass_host": host_s, "floor_ms": floor_ms, "limit_ms": limit_ms,
                                        "floor_GBps": a.floor_gbps, "host_GBps": gbps, "rel_err": err, "go": go,
                                        "gate": "wall <= 1.15 * bytes/13GB/s and rel_err <= 1e-2"}
                if rank == 0:
                    print(f"[epilogue] phase2 host {host_s['ms_median']:.2f} ms "
                          f"[{host_s['ms_min']:.2f}, {host_s['ms_max']:.2f}]  "
                          f"floor {floor_ms:.2f} limit {limit_ms:.2f}  {gbps:.2f} GB/s  "
                          f"rel {err:.2e}  go {go}", flush=True)
                del cpu

        if "3" in phases:
            with Deadline(180, "3", state, a.out, rank):
                if world < 2 or world % 2:
                    state["phases"]["3"] = {"skipped": "need an even world >= 2", "go": None}
                    if rank == 0:
                        print(f"[epilogue] phase3 skipped (world {world})", flush=True)
                elif not os.path.isdir("/dev/shm"):
                    state["phases"]["3"] = {"skipped": "no /dev/shm", "go": None}
                else:
                    flag_bytes = page_up(FLAG_SLOT * max(world, 1))
                    flags = open_shared(f"/dev/shm/paia_dw_flags_{token}", flag_bytes, rank, register=False)
                    shm_holders.append(flags)
                    if rank == 0:
                        flags.mm.seek(0)
                        flags.mm.write(b"\x00" * flag_bytes)
                    barrier()
                    my_flag = flags.addr + rank * FLAG_SLOT
                    peer = rank ^ 1
                    peer_flag = flags.addr + peer * FLAG_SLOT
                    ex.progress_start(my_flag)

                    def wait_flag(addr, want, what):
                        rc = ex.progress_wait(int(addr), int(want), FLAG_TIMEOUT_MS)
                        if rc != 0:
                            raise TimeoutError(f"{what} timed out (cuda error {ex.progress_last_error()})")

                    def ping():
                        nonlocal seq
                        for _ in range(a.ping_iters):
                            seq += 1
                            if rank < peer:
                                ex.progress_record(seq)
                                wait_flag(peer_flag, seq, "ping-pong initiator")
                            else:
                                wait_flag(peer_flag, seq, "ping-pong responder")
                                ex.progress_record(seq)

                    ping_s = measure(ping)
                    us = ping_s["ms_median"] * 1e3 / a.ping_iters
                    state["phases"]["3"] = {"iters": a.ping_iters, "pairs": world // 2, **ping_s,
                                            "us_per_iter": us, "go": None,
                                            "note": "no time gate; consumer is a CPU spin, GPU does not wait"}
                    if rank == 0:
                        print(f"[epilogue] phase3 {a.ping_iters} iters {ping_s['ms_median']:.2f} ms "
                              f"[{ping_s['ms_min']:.2f}, {ping_s['ms_max']:.2f}]  {us:.2f} us/iter",
                              flush=True)

        if "4" in phases:
            with Deadline(240, "4", state, a.out, rank):
                if world < 2:
                    state["phases"]["4"] = {"skipped": "need world >= 2 (NCCL + shared host)", "go": False}
                    if rank == 0:
                        print("[epilogue] phase4 skipped (world < 2)", flush=True)
                elif not os.path.isdir("/dev/shm"):
                    state["phases"]["4"] = {"skipped": "no /dev/shm", "go": False}
                else:
                    layer_n = 4  # one MLP layer: qkv, proj, fc, fc_proj
                    l_shapes = shapes[:layer_n]
                    l_ins = ins[:layer_n]
                    l_numel = sum(m * n for m, n in l_shapes)
                    shard = (l_numel + world - 1) // world
                    padded = shard * world
                    l_offs, o = [], 0
                    for m, n in l_shapes:
                        l_offs.append(o)
                        o += m * n
                    data_bytes = page_up(world * padded * 2)
                    data = open_shared(f"/dev/shm/paia_dw_layer_{token}", data_bytes, rank, register=True)
                    shm_holders.append(data)
                    if rank == 0:
                        data.mm.seek(0)
                        data.mm.write(b"\x00" * data_bytes)
                    barrier()
                    flat_host = data.tensor(count=world * padded).view(world, padded)
                    my_dev = data.dev + rank * padded * 2
                    if "3" not in phases or state["phases"].get("3", {}).get("skipped"):
                        flag_bytes = page_up(FLAG_SLOT * world)
                        flags = open_shared(f"/dev/shm/paia_dw_flags_{token}", flag_bytes, rank, register=False)
                        shm_holders.append(flags)
                        if rank == 0:
                            flags.mm.seek(0)
                            flags.mm.write(b"\x00" * flag_bytes)
                        barrier()
                        ex.progress_start(flags.addr + rank * FLAG_SLOT)
                    else:
                        flags = shm_holders[0]

                    def wait_all(want):
                        for r in range(world):
                            rc = ex.progress_wait(flags.addr + r * FLAG_SLOT, int(want), FLAG_TIMEOUT_MS)
                            if rc != 0:
                                raise TimeoutError(
                                    f"phase4 flag rank {r} timed out (cuda error {ex.progress_last_error()})")

                    def sum_shard():
                        sl = slice(rank * shard, (rank + 1) * shard)
                        acc = torch.zeros(shard, dtype=torch.float32)
                        for r in range(world):
                            acc += flat_host[r, sl].float()
                        return acc.half()

                    def sum_shard_gpu():
                        # copy-engine H2D of every rank's shard (no SMs for transport), add on the GPU
                        sl = slice(rank * shard, (rank + 1) * shard)
                        acc = torch.zeros(shard, dtype=torch.float32, device=dev)
                        for r in range(world):
                            acc += flat_host[r, sl].to(dev, non_blocking=True).float()
                        return acc.half()

                    dev_flat = torch.empty(padded, device=dev, dtype=torch.float16)

                    def fill_device():
                        dev_flat.zero_()
                        for j, (dy, x) in enumerate(l_ins):
                            m, n = l_shapes[j]
                            torch.mm(dy.t(), x, out=dev_flat[l_offs[j]:l_offs[j] + m * n].view(m, n))

                    def run_allreduce():
                        fill_device()
                        dist.all_reduce(dev_flat)

                    shard_out = torch.empty(shard, device=dev, dtype=torch.float16)

                    def run_reducescatter():
                        fill_device()
                        dist.reduce_scatter_tensor(shard_out, dev_flat)

                    def run_fused():
                        nonlocal seq
                        for j, (dy, x) in enumerate(l_ins):
                            dw_gemm(dy, x, my_dev + l_offs[j] * 2, beta=0.0)
                        seq += 1
                        ex.progress_record(seq)
                        wait_all(seq)
                        sum_shard()

                    def run_fused_gpu():
                        nonlocal seq
                        for j, (dy, x) in enumerate(l_ins):
                            dw_gemm(dy, x, my_dev + l_offs[j] * 2, beta=0.0)
                        seq += 1
                        ex.progress_record(seq)
                        wait_all(seq)
                        return sum_shard_gpu()

                    def run_staged():
                        # not fused: cuBLAS -> HBM, copy-engine D2H to the shared host buffer, flag, GPU shard sum
                        nonlocal seq
                        fill_device()
                        flat_host[rank].copy_(dev_flat, non_blocking=True)
                        seq += 1
                        ex.progress_record(seq)
                        wait_all(seq)
                        return sum_shard_gpu()

                    # Numerics once, before the timed reps: fused shard vs the sum of torch.mm across ranks.
                    for j, (dy, x) in enumerate(l_ins):
                        m, n = l_shapes[j]
                        dw_gemm(dy, x, my_dev + l_offs[j] * 2, beta=0.0)
                    seq += 1
                    ex.progress_record(seq)
                    wait_all(seq)
                    got = sum_shard()
                    ref_flat = torch.zeros(padded, device=dev, dtype=torch.float16)
                    for j, (dy, x) in enumerate(l_ins):
                        m, n = l_shapes[j]
                        torch.mm(dy.t(), x, out=ref_flat[l_offs[j]:l_offs[j] + m * n].view(m, n))
                    gathered = [torch.empty_like(ref_flat) for _ in range(world)]
                    dist.all_gather(gathered, ref_flat)
                    truth = torch.stack([g.float() for g in gathered]).sum(0)[rank * shard:(rank + 1) * shard]
                    err = rel_err(got, truth.half())
                    err = max(err, rel_err(run_fused_gpu(), truth.half()))
                    torch.cuda.synchronize()
                    err = max(err, rel_err(run_staged(), truth.half()))
                    torch.cuda.synchronize()

                    gseed = torch.Generator(device=dev).manual_seed(7 + rank)
                    dim = a.gemm_dim
                    side_a = torch.randn(dim, dim, device=dev, dtype=torch.float16, generator=gseed)
                    side_b = torch.randn(dim, dim, device=dev, dtype=torch.float16, generator=gseed)
                    side_c = torch.empty_like(side_a)
                    side = torch.cuda.Stream()

                    def under_load(fn):
                        ready = torch.cuda.Event()
                        kick = torch.cuda.Event()
                        kick.record()
                        side.wait_event(kick)
                        with torch.cuda.stream(side):
                            torch.mm(side_a, side_b, out=side_c)
                            ready.record()
                            for _ in range(31):
                                torch.mm(side_a, side_b, out=side_c)
                        t0 = time.perf_counter()
                        while not ready.query():
                            if time.perf_counter() - t0 > 30:
                                raise TimeoutError("side-stream GEMM did not start")
                        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
                        s.record()
                        fn()
                        e.record()
                        e.synchronize()
                        ms = s.elapsed_time(e)
                        side.synchronize()
                        return ms

                    a_s = measure(run_allreduce, under_load)
                    ap_s = measure(run_reducescatter, under_load)
                    b_s = measure(run_fused, under_load)
                    bg_s = measure(run_fused_gpu, under_load)
                    c_s = measure(run_staged, under_load)
                    faster = (ap_s["ms_median"] - b_s["ms_median"]) / max(ap_s["ms_median"], 1e-9)
                    best = min(b_s["ms_median"], bg_s["ms_median"], c_s["ms_median"])
                    go = best <= 0.9 * ap_s["ms_median"] and err <= 1e-2
                    state["phases"]["4"] = {
                        "layer_gemms": layer_n, "numel": l_numel, "shard": shard, "bytes": l_numel * 2,
                        "a_allreduce": a_s, "a_prime_reduce_scatter": ap_s, "b_fused_rs": b_s,
                        "b_fused_rs_gpu_sum": bg_s, "c_staged_rs_gpu_sum": c_s,
                        "b_vs_aprime": faster, "rel_err": err, "go": go,
                        "gate": "best of (b, b_gpu, c) >= 10% faster than (a') and rel_err <= 1e-2",
                        "side_gemm": dim,
                    }
                    if rank == 0:
                        print(f"[epilogue] phase4 a {a_s['ms_median']:.2f} ms  "
                              f"a' {ap_s['ms_median']:.2f} ms  b {b_s['ms_median']:.2f} ms  "
                              f"b_gpu {bg_s['ms_median']:.2f} ms  c {c_s['ms_median']:.2f} ms  "
                              f"b vs a' {faster * 100:.1f}%  rel {err:.2e}  go {go}", flush=True)

        gated = [state["phases"][k] for k in ("1", "2", "4") if k in state["phases"]]
        state["go"] = bool(gated) and all(p.get("go") is True for p in gated)
        if rank == 0:
            print(f"[epilogue] OVERALL go {state['go']}", flush=True)
            write_json(a.out, state)
    except Exception as e:
        state["aborted"] = f"{type(e).__name__}: {e}"
        state["go"] = False
        if rank == 0:
            print(f"[epilogue] FAILED {state['aborted']}", flush=True)
            write_json(a.out, state)
        raise
    finally:
        try:
            ex.progress_stop()
        except Exception:
            pass
        for shm in shm_holders:
            try:
                shm.close(unlink=False)
            except Exception:
                pass
        if dist.is_initialized():
            dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
