"""Fused-send feasibility: weight-gradient GEMMs whose epilogue writes straight to mapped pinned host memory.

    torchrun --standalone --nproc_per_node 4 bench/fused_gemm.py --out x.json [--model 350M --tokens 2048]

All 4 GPUs run the same sequence at once (no communication; host memory and links are shared, as in DDP). The
sequence is one backward's weight-gradient GEMMs (dW = dY^T @ X per Linear, fp16 in, fp32 accumulate, fp16 out),
24 layers x (qkv, proj, fc, fc_proj) for 350M. Variants:
  cublas        torch.mm -> HBM (compute only)
  triton        same GEMM in Triton -> HBM (checks Triton vs cuBLAS speed)
  cublas_ce     torch.mm -> HBM, then cudaMemcpyAsync D2H on a side stream (copy engine, SM-free), overlapped
  triton_zc     Triton GEMM, epilogue stores the tile to mapped host memory (fused send, zero-copy)
  triton_zc_b1  same, epilogue also loads a partial from mapped host memory and adds it (beta=1: one fused
                reduce step, as in a host-staged ring; the partial is just a host buffer here)
Time = start event -> all streams done, per rep, max over ranks; median [min, max] over reps; warmup discarded.
GB/s = output bytes sent to host / time (per GPU). Numerics: every variant's output (device or host) vs cuBLAS.
"""
import argparse
import json
import os
import statistics
import sys

import torch
import torch.distributed as dist
import triton
import triton.language as tl

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@triton.jit
def mm_kernel(a_ptr, b_ptr, c_ptr, d_ptr, M, N, K, sam, sak, sbk, sbn, scm, scn,
              BETA: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GM: tl.constexpr):
    pid = tl.program_id(0)
    npm, npn = tl.cdiv(M, BM), tl.cdiv(N, BN)
    gid = pid // (GM * npn)
    fm = gid * GM
    gs = min(npm - fm, GM)
    pm = fm + (pid % (GM * npn)) % gs
    pn = (pid % (GM * npn)) // gs
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a = a_ptr + rm[:, None] * sam + rk[None, :] * sak
    b = b_ptr + rk[:, None] * sbk + rn[None, :] * sbn
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BK)):
        km = rk < K - k * BK
        acc += tl.dot(tl.load(a, mask=km[None, :], other=0.0), tl.load(b, mask=km[:, None], other=0.0))
        a += BK * sak
        b += BK * sbk
    cm = (rm[:, None] < M) & (rn[None, :] < N)
    off = rm[:, None] * scm + rn[None, :] * scn
    if BETA:
        acc += tl.load(d_ptr + off, mask=cm, other=0.0).to(tl.float32)
    tl.store(c_ptr + off, acc.to(tl.float16), mask=cm)


class RawPtr:
    """Lets Triton take a raw (mapped host) address like a tensor."""
    def __init__(self, ptr, dtype=torch.float16):
        self.ptr, self.dtype = ptr, dtype

    def data_ptr(self):
        return self.ptr


def tmm(a, b, c, d=None, BM=128, BN=128, BK=32, GM=8, warps=4, stages=2):
    """c = a @ b (+ d). a [M,K] (strided ok), b [K,N]; c, d: tensors or RawPtr of a contiguous [M,N] fp16 buffer."""
    M, K = a.shape
    N = b.shape[1]
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
    mm_kernel[grid](a, b, c, d if d is not None else c, M, N, K, a.stride(0), a.stride(1), b.stride(0), b.stride(1),
                    N, 1, BETA=d is not None, BM=BM, BN=BN, BK=BK, GM=GM, num_warps=warps, num_stages=stages)


SHAPES = {"350M": (24, 1024), "124M": (12, 768), "tiny": (2, 128)}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="350M", choices=sorted(SHAPES))
    p.add_argument("--tokens", type=int, default=2048)
    p.add_argument("--reps", type=int, default=10)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--variants", default="cublas,triton,cublas_ce,triton_zc,triton_zc_b1")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    local = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    dist.init_process_group("nccl", device_id=dev)
    rank, world = dist.get_rank(), dist.get_world_size()
    from bench.kernels import build, ext
    build(rank, dist.group.WORLD)

    layers, d = SHAPES[a.model]
    T = a.tokens
    g = torch.Generator(device=dev).manual_seed(rank)
    shapes = [(3 * d, d), (d, d), (4 * d, d), (d, 4 * d)] * layers  # (out, in) per Linear
    # per GEMM: dY [T, out], X [T, in]; dW [out, in] = dY^T @ X
    ins = [(torch.randn(T, o, device=dev, dtype=torch.float16, generator=g) * 0.1,
            torch.randn(T, i, device=dev, dtype=torch.float16, generator=g) * 0.1) for o, i in shapes]
    outs = [torch.empty(o, i, device=dev, dtype=torch.float16) for o, i in shapes]
    nbytes = sum(o * i * 2 for o, i in shapes)
    host = torch.empty(nbytes // 2, dtype=torch.float16, pin_memory=True)       # destination (D2H)
    part = torch.randn(nbytes // 2, generator=torch.Generator().manual_seed(7 + rank)).half().pin_memory()  # beta=1 source
    hptr = ext().host_device_ptr(host.data_ptr())
    pptr = ext().host_device_ptr(part.data_ptr())
    offs, o_ = [], 0
    for o, i in shapes:
        offs.append(o_)
        o_ += o * i * 2
    side = torch.cuda.Stream()
    ev_done = [torch.cuda.Event() for _ in shapes]

    def run(v):
        cur = torch.cuda.current_stream()
        for j, ((dy, x), w) in enumerate(zip(ins, outs)):
            if v in ("cublas", "cublas_ce"):
                torch.mm(dy.t(), x, out=w)
            elif v == "triton":
                tmm(dy.t(), x, w)
            elif v == "triton_zc":
                tmm(dy.t(), x, RawPtr(hptr + offs[j]))
            elif v == "triton_zc_b1":
                tmm(dy.t(), x, RawPtr(hptr + offs[j]), RawPtr(pptr + offs[j]))
            if v == "cublas_ce":
                ev_done[j].record(cur)
                side.wait_event(ev_done[j])
                with torch.cuda.stream(side):
                    ext().memcpy_async(host.data_ptr() + offs[j], w.data_ptr(), w.numel() * 2)
        if v == "cublas_ce":
            cur.wait_stream(side)

    # numerics vs cuBLAS
    ref = [torch.mm(dy.t(), x) for dy, x in ins]
    errs = {}
    for v in a.variants.split(","):
        host.zero_()
        torch.cuda.synchronize()
        run(v)
        torch.cuda.synchronize()
        e = 0.0
        for j, r in enumerate(ref):
            o, i = shapes[j]
            if v in ("cublas", "triton"):
                got = outs[j].float()
            else:
                got = host[offs[j] // 2: offs[j] // 2 + o * i].view(o, i).to(dev).float()
                if v == "triton_zc_b1":
                    got = got - part[offs[j] // 2: offs[j] // 2 + o * i].view(o, i).to(dev).float()
            e = max(e, ((got - r.float()).norm() / r.float().norm()).item())
        errs[v] = e
    del ref

    res = {}
    for v in a.variants.split(","):
        ts = []
        for it in range(a.warmup + a.reps):
            dist.barrier()
            torch.cuda.synchronize()
            s, t = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            run(v)
            t.record()
            torch.cuda.synchronize()
            ms = torch.tensor([s.elapsed_time(t)], device=dev)
            dist.all_reduce(ms, op=dist.ReduceOp.MAX)
            if it >= a.warmup:
                ts.append(ms.item())
        m = statistics.median(ts)
        res[v] = {"ms_median": m, "ms_min": min(ts), "ms_max": max(ts), "reps": ts,
                  "host_GBps": (nbytes / 1e9) / (m / 1e3) if v not in ("cublas", "triton") else None,
                  "rel_err_vs_cublas": errs[v]}
        if rank == 0:
            print(f"[fused] {v:14s} {m:8.2f} ms [{min(ts):.2f}, {max(ts):.2f}]  err {errs[v]:.1e}"
                  + (f"  {res[v]['host_GBps']:.2f} GB/s to host" if res[v]["host_GBps"] else ""), flush=True)
    if rank == 0 and a.out:
        from env.meta import collect_meta
        with open(a.out, "w", newline="\n") as f:
            json.dump({"kind": "fused_gemm", "meta": collect_meta(), "model": a.model, "tokens": T, "world": world,
                       "n_gemms": len(shapes), "bytes_out_per_gpu": nbytes, "results": res}, f, indent=1)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
