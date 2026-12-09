"""Host-side probes (one GPU process): torch CPU add throughput vs threads, pinned-memory limits,
peer-access matrix, single-GPU pageable/pinned copy smoke test, profiler (CUPTI) check, cpp_extension toolchain check.

    python bench/phase0/host_probe.py OUT_DIR
Writes OUT_DIR/host_probe.json. Copy numbers here are smoke tests only; bench/routes.py measures routes properly.
"""
import json
import os
import sys
import time
import traceback

import torch

from env.meta import collect_meta

OUT = sys.argv[1]
res = {"meta": collect_meta()}


def section(name):
    def deco(fn):
        try:
            res[name] = fn()
        except Exception:
            res[name] = {"error": traceback.format_exc(limit=3)}
        print(f"[host_probe] {name}: {json.dumps(res[name])[:300]}", flush=True)
    return deco


@section("cpu_add")
def _():
    # out = a + b on fp32 host tensors, 256 MiB each: bytes moved = 3 x 256 MiB per op.
    n = 64 * 1024 * 1024
    a, b, c = torch.ones(n), torch.ones(n), torch.empty(n)
    out = {}
    for th in [1, 4, 8, 16, int(os.environ.get("SLURM_CPUS_ON_NODE", "16"))]:
        torch.set_num_threads(th)
        for _ in range(2):
            torch.add(a, b, out=c)
        ts = []
        for _ in range(5):
            t = time.perf_counter()
            torch.add(a, b, out=c)
            ts.append(time.perf_counter() - t)
        ts.sort()
        out[th] = {"median_GBps": round(3 * n * 4 / ts[2] / 1e9, 1), "min_s": ts[0], "max_s": ts[-1]}
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_ON_NODE", "16")))
    return out


@section("peer_access")
def _():
    n = torch.cuda.device_count()
    return {f"{i}->{j}": torch.cuda.can_device_access_peer(i, j) for i in range(n) for j in range(n) if i != j}


@section("pinned_alloc")
def _():
    out = {}
    held = []
    total = 0
    for gb in [1, 2, 4, 8, 8, 8]:
        t = time.perf_counter()
        try:
            held.append(torch.empty(gb << 30, dtype=torch.uint8, pin_memory=True))
            total += gb
            out[f"cum_{total}GB"] = {"ok": True, "alloc_s": round(time.perf_counter() - t, 2)}
        except Exception as e:
            out[f"cum_{total + gb}GB"] = {"ok": False, "err": str(e)[:200]}
            break
    del held
    return out


@section("copy_smoke_per_gpu")
def _():
    # 256 MiB, each GPU alone, pinned host buffer, default stream. Smoke test of link health only.
    size = 256 << 20
    host = torch.empty(size, dtype=torch.uint8, pin_memory=True)
    out = {}
    for d in range(torch.cuda.device_count()):
        dev = torch.empty(size, dtype=torch.uint8, device=d)
        with torch.cuda.device(d):
            r = {}
            for name, fn in [("h2d", lambda: dev.copy_(host, non_blocking=True)), ("d2h", lambda: host.copy_(dev, non_blocking=True))]:
                for _ in range(3):
                    fn()
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                ts = []
                for _ in range(5):
                    s.record(); fn(); e.record(); e.synchronize()
                    ts.append(s.elapsed_time(e) / 1e3)
                ts.sort()
                r[name + "_GBps"] = round(size / ts[2] / 1e9, 2)
            out[d] = r
        del dev
    return out


@section("profiler_cupti")
def _():
    from torch.profiler import ProfilerActivity, profile
    x = torch.randn(2048, 2048, device=0)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        for _ in range(3):
            y = x @ x
        torch.cuda.synchronize()
    names = [e.key for e in p.key_averages() if e.device_time_total > 0]
    return {"cuda_kernels_seen": len(names), "example": names[:3]}


@section("cpp_extension")
def _():
    from torch.utils.cpp_extension import load_inline
    src = r"""
    __global__ void add1(float* x, int n){int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) x[i]+=1.f;}
    void run(torch::Tensor x){add1<<<(x.numel()+255)/256,256>>>(x.data_ptr<float>(), x.numel());}
    """
    t = time.perf_counter()
    m = load_inline("paia_probe_ext", cpp_sources="void run(torch::Tensor x);", cuda_sources=src, functions=["run"],
                    extra_cuda_cflags=["-arch=sm_75"], verbose=False)
    x = torch.zeros(1000, device=0)
    m.run(x)
    return {"ok": bool((x == 1).all().item()), "build_s": round(time.perf_counter() - t, 1),
            "nvcc": os.popen("nvcc --version | tail -1").read().strip()}


@section("nccl_options")
def _():
    import torch.distributed as dist
    o = dist.ProcessGroupNCCL.Options()
    cfg = getattr(o, "config", None)
    return {"has_config": cfg is not None,
            "config_fields": [f for f in dir(cfg) if not f.startswith("_")] if cfg is not None else None}


with open(os.path.join(OUT, "host_probe.json"), "w") as f:
    json.dump(res, f, indent=2, default=str)
