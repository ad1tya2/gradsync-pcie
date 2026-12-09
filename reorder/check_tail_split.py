"""In-job numerics gate for reorder/tail_split.py on the real GPUs (run before any timing).

    torchrun --standalone --nproc_per_node 4 -m reorder.check_tail_split --model 124M --micro-batch 2 --out x.json

For each config: stock DDP and tail_split DDP from the same seed see the same per-rank batches for 2 optimizer-step
backwards (no optimizer in between, so only the reduction differs). Per parameter and step,
err = ||g_ts - g_stock|| / max(||g_stock||, 1e-6 * ||G_stock||) (the floor keeps exactly-zero true gradients such as
the attention key bias, which are pure summation noise, from dominating). Also: the tied gradient must be
bitwise identical on every rank. fp32 configs must have err <= --tol-fp32 (1e-5); fp16-autocast configs (fixed loss
scale 1024, no GradScaler) <= --tol-fp16 (1e-3); head_dtype=fp16 is lossy and only reported. Exit 1 on failure.
"""
import argparse
import contextlib
import datetime
import json
import os
import sys

import torch
import torch.distributed as dist

from reorder.tail_split import TailSplit
from train.model import CONFIGS, GPT
from train.train import build_ddp, install_hook

# (name, lookup_mode, head_transport, accum, precision, head_dtype, gated[, comm hook on both sides])
CHECKS = [
    ("ag_nccl_a1_fp32", "allgather", "nccl", 1, "fp32", "fp32", True),
    ("ag_sep_a2_fp32", "allgather", "nccl_sep", 2, "fp32", "fp32", True),
    ("dense_nccl_a1_fp32", "dense", "nccl", 1, "fp32", "fp32", True),
    ("ag_sep_a1_fp16ac", "allgather", "nccl_sep", 1, "fp16", "fp32", True),
    ("ag_sep_a1_fp16ac_h16", "allgather", "nccl_sep", 1, "fp16", "fp16", False),
    # timed combination: DDP buckets via fp16_compress_hook on both sides, head in fp16 (comm lossy -> fp16 tol)
    ("ag_nccl_a1_fp32_fp16hook_h16", "allgather", "nccl", 1, "fp32", "fp16", True, "train.baseline_hooks:fp16"),
    # fp16 lookup gather (lossy) vs stock fp32: fp16 tol
    ("ag_nccl_a1_fp32_l16", "allgather", "nccl", 1, "fp32", "fp32", True, None, "fp16"),
    # fp16 lookup gather under fp16 autocast (scaled grads go through .half()): vs stock fp16 autocast, fp16 tol
    ("ag_nccl_a1_fp16ac_l16", "allgather", "nccl", 1, "fp16", "fp32", True, None, "fp16"),
]


def grads_for(ddp, batches, accum, fp16):
    out = []
    for step in batches:
        for m in range(accum):
            x, y = step[m]
            ctx = ddp.no_sync() if m < accum - 1 else contextlib.nullcontext()
            with ctx:
                with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
                    loss = ddp(x, y)[1]
                (loss * (1024.0 if fp16 else 1.0) / accum).backward()
        out.append({n: p.grad.detach().clone() for n, p in ddp.module.named_parameters()})
        ddp.module.zero_grad(set_to_none=True)
    return out


def compare(ref, got):
    gnorm = torch.sqrt(sum(g.double().pow(2).sum() for g in ref.values())).item()
    worst, worst_name = 0.0, None
    for n, a in ref.items():
        e = (got[n].double() - a.double()).norm().item() / max(a.double().norm().item(), 1e-6 * gnorm)
        if e > worst:
            worst, worst_name = e, n
    return worst, worst_name


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="124M", choices=sorted(CONFIGS))
    p.add_argument("--micro-batch", type=int, default=2)
    p.add_argument("--tol-fp32", type=float, default=1e-5)
    p.add_argument("--tol-fp16", type=float, default=1e-3)
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    local = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    dist.init_process_group("nccl", device_id=dev, timeout=datetime.timedelta(minutes=5))
    rank, world = dist.get_rank(), dist.get_world_size()
    cfg = CONFIGS[a.model]
    rows, ok = [], True
    for name, mode, transport, accum, prec, hd, gated, *hk in CHECKS:
        hook = hk[0] if hk else None
        ld = hk[1] if len(hk) > 1 else "fp32"
        g = torch.Generator(device=dev).manual_seed(100 + rank)
        batches = [[(t[:, :-1], t[:, 1:]) for t in
                    (torch.randint(0, cfg.vocab_size, (a.micro_batch, cfg.block_size + 1), device=dev, generator=g)
                     for _ in range(accum))] for _ in range(2)]
        torch.manual_seed(0)
        ref = GPT(cfg).to(dev)
        ref_ddp = build_ddp(ref, dev)
        if hook:
            install_hook(ref_ddp, hook, dist.group.WORLD)
        ref_g = grads_for(ref_ddp, batches, accum, prec == "fp16")
        del ref_ddp
        del ref
        torch.cuda.empty_cache()
        torch.manual_seed(0)
        ts = GPT(cfg).to(dev)
        h = TailSplit(ts, dist.group.WORLD, head_transport=transport, lookup_mode=mode, head_dtype=hd,
                      lookup_dtype=ld)
        ddp = build_ddp(ts, dev)
        h.bind(ddp)
        if hook:
            install_hook(ddp, hook, dist.group.WORLD)
        ts_g = grads_for(ddp, batches, accum, prec == "fp16")
        del ts, ddp, h
        torch.cuda.empty_cache()
        errs = [compare(r, t) for r, t in zip(ref_g, ts_g)]
        err, where = max(errs, key=lambda t: t[0])
        # tied gradient identical on every rank
        wg = ts_g[-1]["transformer.wte.weight"]
        w0 = wg.clone()
        dist.broadcast(w0, 0)
        same = torch.tensor([float(torch.equal(w0, wg))], device=dev)
        dist.all_reduce(same, op=dist.ReduceOp.MIN)
        e_all = torch.tensor([err], device=dev, dtype=torch.float64)
        dist.all_reduce(e_all, op=dist.ReduceOp.MAX)
        err = e_all.item()
        tol = a.tol_fp32 if prec == "fp32" and not hook and hd == "fp32" and ld == "fp32" else a.tol_fp16
        passed = (err <= tol and same.item() == 1.0) if gated else True
        ok &= passed
        rows.append({"check": name, "lookup_mode": mode, "head_transport": transport, "accum": accum,
                     "precision": prec, "head_dtype": hd, "lookup_dtype": ld, "hook": hook or "stock", "gated": gated, "tol": tol, "max_rel_err": err,
                     "worst_param_rank0": where, "ranks_bitwise_equal": same.item() == 1.0, "passed": passed})
        if rank == 0:
            print(f"[check_tail_split] {name}: max rel err {err:.3e} (worst {where}) ranks equal "
                  f"{same.item() == 1.0} tol {tol:g} gated {gated} -> {'PASS' if passed else 'FAIL'}", flush=True)
        del ref_g, ts_g
        torch.cuda.empty_cache()
    if rank == 0 and a.out:
        from env.meta import collect_meta
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            json.dump({"kind": "tail_split_numerics", "meta": collect_meta(), "model": a.model,
                       "micro_batch": a.micro_batch, "world": world, "ok": ok, "checks": rows}, f, indent=1)
    dist.destroy_process_group()
    if rank == 0:
        print(f"[check_tail_split] {'ALL PASS' if ok else 'FAILED'}", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
