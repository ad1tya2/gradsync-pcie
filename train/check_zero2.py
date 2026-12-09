"""In-job numerics gate for train/zero2.py (run before any timing).

    torchrun --standalone --nproc_per_node 4 -m train.check_zero2 --model 124M --micro-batch 2 --out x.json

Same protocol as reorder/check_tail_split.py: stock DDP and the zero2 model, built from the same seed, see the same
per-rank batches for 2 backward passes without an optimizer step in between; the zero2 gradient shards are
all-gathered and compared per parameter: err = ||g - g_ref|| / max(||g_ref||, 1e-6 * ||G_ref||).
Then 3 AdamW steps (fused, as in train.py) on both and the full parameters are compared with one whole-model norm
||P - P_ref|| / ||P_ref|| (per tensor, AdamW turns the summation noise of exactly-zero gradients, e.g. the attention
key bias, into +-lr steps; the worst tensor is reported for information) (this also
exercises the sharded optimizer, and for tail_split the replicated tied weight, which must stay bitwise identical on
every rank).

Checks:
  z2_fp32           zero2 fp32 comm, fp32 compute         vs DDP fp32           gate --tol-fp32 (grads), --tol-step
  z2_ts_fp32        + tail_split (fp32 head / gather)     vs DDP fp32           same gates
  z2_fp16ac         zero2 fp16 comm, fp16 autocast        vs DDP fp16_compress  gate --tol-fp16 (lossy both sides)
  z2_ts_fp16ac      + tail_split fp16 head + fp16 gather  vs DDP fp16_compress  gate --tol-fp16
fp16 rows use a fixed loss scale of 1024 for the gradient comparison (no scaler), like check_tail_split.
"""
import argparse
import contextlib
import datetime
import json
import os
import sys

import torch
import torch.distributed as dist

from reorder.check_tail_split import compare
from reorder.tail_split import TailSplit
from train import zero2 as z2
from train.model import CONFIGS, GPT
from train.train import build_ddp, install_hook, make_optimizer

# name, precision, comm dtype, tail_split
CHECKS = [
    ("z2_fp32", "fp32", "fp32", False),
    ("z2_ts_fp32", "fp32", "fp32", True),
    ("z2_fp16ac", "fp16", "fp16", False),
    ("z2_ts_fp16ac", "fp16", "fp16", True),
]


def global_err(ref, got):
    num = sum((got[n].double() - a.double()).pow(2).sum() for n, a in ref.items())
    den = sum(a.double().pow(2).sum() for a in ref.values())
    return (num / den).sqrt().item()


def build(cfg, dev, kind, comm, ts):
    torch.manual_seed(0)
    m = GPT(cfg).to(dev)
    h = None
    if ts:
        kw = dict(head_dtype="fp16", lookup_dtype="fp16") if comm == "fp16" else {}
        h = TailSplit(m, dist.group.WORLD, head_transport="nccl", lookup_mode="allgather", **kw)
    if kind == "ddp":
        net = build_ddp(m, dev)
        if comm == "fp16":
            install_hook(net, "train.baseline_hooks:fp16", dist.group.WORLD)
        return m, net, h
    net = z2.wrap(m, comm_dtype=comm, prefetch=2, ignored={h.weight} if h else None)
    if h:
        h.bind(z2.SyncFlag(), None)
    return m, net, h


def run(model, net, batches, fp16, steps_opt, dev, optim="fused"):
    grads, losses = [], []
    for x, y in batches:
        with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
            loss = net(x, y)[1]
        (loss * (1024.0 if fp16 else 1.0)).backward()
        grads.append(z2.full_grads(model))
        model.zero_grad(set_to_none=True)
    opt, _ = make_optimizer(model, 6e-4, dev, optim)
    for x, y in batches[:steps_opt]:
        with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
            loss = net(x, y)[1]
        (loss * (1024.0 if fp16 else 1.0)).backward()
        if fp16:
            for p in model.parameters():
                if p.grad is not None:
                    p.grad.div_(1024.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        losses.append(loss.item())
    return grads, z2.full_params(model), losses


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="124M", choices=sorted(CONFIGS))
    p.add_argument("--micro-batch", type=int, default=2)
    p.add_argument("--tol-fp32", type=float, default=1e-5)
    p.add_argument("--tol-step", type=float, default=1e-4, help="whole-model param rel err after 3 AdamW steps")
    p.add_argument("--tol-fp16", type=float, default=1e-2)
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"], help="cpu = gloo smoke test (fp32 rows only)")
    p.add_argument("--only", default=None, help="comma list of check names (default: all)")
    p.add_argument("--optim", default="fused", choices=["fused", "foreach"], help="AdamW implementation, both sides")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    if a.device == "cuda":
        local = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local)
        dev = torch.device("cuda", local)
        dist.init_process_group("nccl", device_id=dev, timeout=datetime.timedelta(minutes=5))
    else:
        dev = torch.device("cpu")
        dist.init_process_group("gloo", timeout=datetime.timedelta(minutes=5))
    rank, world = dist.get_rank(), dist.get_world_size()
    cfg = CONFIGS[a.model]
    rows, ok = [], True
    only = set(a.only.split(",")) if a.only else None
    for name, prec, comm, ts in CHECKS:
        if only is not None and name not in only:
            continue
        fp16 = prec == "fp16"
        if fp16 and a.device == "cpu":
            continue
        g = torch.Generator(device=dev).manual_seed(100 + rank)
        batches = [(t[:, :-1], t[:, 1:]) for t in
                   (torch.randint(0, cfg.vocab_size, (a.micro_batch, cfg.block_size + 1), device=dev, generator=g)
                    for _ in range(3))]
        res = {}
        for kind in ("ddp", "z2"):
            m, net, h = build(cfg, dev, kind, comm, ts and kind == "z2")
            res[kind] = run(m, net, batches, fp16, 3, dev, a.optim)
            del m, net, h
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        (rg, rp, rl), (zg, zp, zl) = res["ddp"], res["z2"]
        gerr, gwhere = max((compare(r, t) for r, t in zip(rg, zg)), key=lambda t: t[0])
        perr = global_err(rp, zp)  # whole-model norm: per-tensor errors blow up on zero-gradient biases (AdamW
        _, pwhere = compare(rp, zp)  # turns summation noise into +-lr steps), a sharding bug would be O(1)
        # the replicated tied weight (tail_split) must be bitwise identical on every rank after the steps
        w = zp["transformer.wte.weight"]
        w0 = w.clone()
        dist.broadcast(w0, 0)
        same = torch.tensor([float(torch.equal(w0, w))], device=dev)
        dist.all_reduce(same, op=dist.ReduceOp.MIN)
        errs = torch.tensor([gerr, perr], device=dev, dtype=torch.float64)
        dist.all_reduce(errs, op=dist.ReduceOp.MAX)
        gerr, perr = errs.tolist()
        gtol = a.tol_fp16 if fp16 else a.tol_fp32
        ptol = a.tol_fp16 if fp16 else a.tol_step
        passed = gerr <= gtol and perr <= ptol and same.item() == 1.0
        ok &= passed
        row = {"check": name, "precision": prec, "comm_dtype": comm, "tail_split": ts, "grad_rel_err": gerr,
               "grad_tol": gtol, "worst_grad_param_rank0": gwhere, "param_rel_err_after_3_adamw": perr,
               "param_tol": ptol, "worst_param_rank0": pwhere, "tied_weight_ranks_equal": same.item() == 1.0,
               "losses_ddp": rl, "losses_z2": zl, "passed": passed}
        rows.append(row)
        if rank == 0:
            print(f"[check_zero2] {name}: grad err {gerr:.3e} ({gwhere}) tol {gtol:g}; params after 3 AdamW "
                  f"{perr:.3e} ({pwhere}) tol {ptol:g}; tied equal {same.item() == 1.0}; losses ddp "
                  f"{[round(v, 5) for v in rl]} z2 {[round(v, 5) for v in zl]} -> {'PASS' if passed else 'FAIL'}",
                  flush=True)
    if rank == 0 and a.out:
        from env.meta import collect_meta
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            json.dump({"kind": "zero2_numerics", "meta": collect_meta(), "model": a.model,
                       "micro_batch": a.micro_batch, "world": world, "optim": a.optim, "ok": ok, "checks": rows}, f, indent=1)
    dist.destroy_process_group()
    if rank == 0:
        print(f"[check_zero2] {'ALL PASS' if ok else 'FAILED'}", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
