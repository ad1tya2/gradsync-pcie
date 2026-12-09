"""Four-rank coalescing numerics check; also the shared worker for CPU tests.

Run on 4 GPUs:
  torchrun --standalone --nproc_per_node=4 -m reorder.check_coalescing --out gate.json
Default tiny model exercises the full matrix cheaply, including ZeRO-2; --model 124M
--patterns mixed --micro-batch 2. Compare against the
uncoalesced TailSplit with identical settings. First probe three gradients without any
optimizer updates (identical weights), then compare three AdamW updates separately,
as in check_tail_split/check_zero2. Gradient gates
retain check_tail_split's 1e-5 fp32 / 1e-3 fp16 tolerances; optimizer gate retains
check_zero2's 1e-4 whole-model tolerance. CPU tests additionally use the
per-tensor fp32 assert_close tolerances. The optimizer uses eps=1e-6 as in the
CPU tests: key-bias gradients are mathematically zero and Adam otherwise amplifies
summation noise. CUDA tests use fused AdamW and fp16 autocast + dynamic loss scaling,
starting at 1024 as in check_tail_split. All gradients/parameters must be finite;
skipped optimizer updates fail the gate, so unchanged parameters cannot hide overflow.
"""
import argparse
import contextlib
import datetime
import gc
import json
import os

import torch
import torch.distributed as dist

from reorder.check_tail_split import compare
from reorder.tail_split import TailSplit
from train.model import CONFIGS, GPT
from train.train import build_ddp, make_optimizer

TIED = "transformer.wte.weight"


def batch(cfg, pattern, step, micro, rank, mb, device):
    # Both token count and unique count change across updates; all-unique IDs on each rank
    # still overlap across ranks, so reconstruction must also sum shared IDs globally.
    seq = max(2, cfg.block_size // (1 + step % 3))
    n = mb * seq
    pos = torch.arange(n, device=device)
    if pattern == "unique":
        if n > cfg.vocab_size:
            raise ValueError("unique pattern needs micro_batch * seq <= vocab")
        ids = (pos + rank * 7 + step) % cfg.vocab_size
    elif pattern == "repeated":
        ids = pos * 0 + (step + micro) % cfg.vocab_size
    elif pattern == "mixed":
        # Deliberately unequal counts: rank0 has one ID, the last rank has many.
        k = min(cfg.vocab_size, 1 + rank * (11 + step * 3) + micro)
        ids = (pos % k + step * 31) % cfg.vocab_size
    else:
        raise ValueError(pattern)
    x = ids.reshape(mb, seq)
    y = (x + pos.reshape(mb, seq) % 17 + 1) % cfg.vocab_size
    return x, y


def ranks_equal(t):
    t0 = t.detach().clone()
    dist.broadcast(t0, src=0)
    same = torch.tensor(int(torch.equal(t0, t)), device=t.device)
    dist.all_reduce(same, op=dist.ReduceOp.MIN)
    return bool(same.item())


def lookup_edge_checks(device):
    """Exercise fp16 range handling independently of the dense head masking lookup errors."""
    h = TailSplit(GPT(CONFIGS["tiny"]).to(device), lookup_dtype="fp16", lookup_coalesce=True)
    h._alloc_bufs(device, torch.float32)
    capacity_ptr = None
    for step, count in enumerate((19, 3, 19, 0, 8192)):
        num = count if dist.get_rank() else 0
        ids = (torch.arange(num, device=device) % (dist.get_rank() + 1) + step * 7).long()
        if step == 1:
            ids.fill_(7 + dist.get_rank() % 2)
        if step == 4:
            ids.fill_(28)
        prepared = h._prepare_lookup(ids)
        if capacity_ptr is None:
            capacity_ptr = h.all_dx.data_ptr()
        assert h.all_dx.data_ptr() == capacity_ptr, "smaller active payloads must reuse capacity"
        h._micro_sync = True
        grads = torch.full((num, 64), 40000.0, device=device)
        if step == 1:
            # Same-ID signed cancellation with an exactly representable 0.25 residual.
            grads[1::2].neg_()
            if num:
                grads[-1].fill_(0.25)
            grads[:, 1::2].neg_()
        if step == 4:
            # Dividing every sum by multiplicity would underflow this residual in fp16.
            grads.zero_()
            if num:
                grads[-1].fill_(1e-4)
        h._lookup_backward(ids, grads, prepared)
        for work in h._look_work:
            work.wait()
        got = h._reconstruct_lookup() / dist.get_world_size()
        want = torch.ops.aten.embedding_dense_backward(grads.half().float(), ids, h.vocab, -1, False)
        want.div_(dist.get_world_size())
        dist.all_reduce(want)
        assert torch.isfinite(got).all()
        torch.testing.assert_close(got, want, rtol=1e-3, atol=1e-7)
        assert ranks_equal(got)
        if step:
            assert not got[0].any(), "ID 0 padding must contribute zero"
        if step == 4:
            assert got[28].abs().min() > 0, "small residual must survive fp16 transport"
    assert h.lookup_stats[3]["unique_counts"] == [0] * dist.get_world_size()
    assert h.lookup_stats[3]["padded_rows_per_rank"] == 1
    return {"passed": True, "cases": ["overflow", "signed_cancellation", "changing_counts",
                                       "empty_ranks", "small_residual"], "lookup_stats": h.lookup_stats}


def trajectory(cfg, device, coalesce, dtype, accum, pattern, strategy, mb=2, steps=3):
    from train import zero2 as z2

    torch.manual_seed(0)
    model = GPT(cfg).to(device)
    fp16 = device.type == "cuda" and dtype == "fp16"
    # Preserve the production ZeRO-2 head accounting in its fp16 configuration.
    hd = "fp16" if fp16 and strategy == "zero2" else "fp32"
    handle = TailSplit(model, lookup_dtype=dtype, head_dtype=hd, lookup_coalesce=coalesce)
    if strategy == "zero2":
        net = z2.wrap(model, comm_dtype=dtype, ignored={handle.weight})
        flag = z2.SyncFlag()
        handle.bind(flag)
        scaler = z2.ShardScaler(device, enabled=fp16, init_scale=1024)
    else:
        net = build_ddp(model, device, bucket_cap_mb=0.02 if cfg is CONFIGS["tiny"] else 5)
        flag = None
        handle.bind(net)
        scaler = torch.amp.GradScaler("cuda", enabled=fp16, init_scale=1024)
    opt, _ = make_optimizer(model, 1e-3, device)
    for group in opt.param_groups:
        group["eps"] = 1e-6
    gradients, params, tied_equal, losses = [], [], True, []
    finite, skipped = True, 0
    rank = dist.get_rank()
    for phase in ("gradient_probes", "optimizer_updates"):
        for s in range(steps):
            for m in range(accum):
                sync = m == accum - 1
                if flag is not None:
                    net.set_requires_gradient_sync(sync)
                    flag.require_backward_grad_sync = sync
                ctx = net.no_sync() if not sync and strategy == "ddp" else contextlib.nullcontext()
                with ctx:
                    x, y = batch(cfg, pattern, s, m, rank, mb, device)
                    with torch.autocast(device.type, dtype=torch.float16, enabled=fp16):
                        loss = net(x, y)[1]
                    scaler.scale(loss / accum).backward()
                if not sync:
                    assert handle.weight.grad is None, "no_sync must defer publishing tied gradient"
            grads = z2.full_grads(model)
            finite &= all(torch.isfinite(g).all().item() for g in grads.values())
            tied_equal &= ranks_equal(handle.weight.grad)
            if phase == "gradient_probes":
                # No optimizer changes: isolate reduction error from later model divergence.
                gradients.append({n: g.cpu() for n, g in grads.items()})
                opt.zero_grad(set_to_none=True)
                continue
            previous_scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            skipped += int(scaler.get_scale() < previous_scale)
            tied_equal &= ranks_equal(handle.weight)
            params.append({n: p.cpu() for n, p in z2.full_params(model).items()})
            finite &= all(torch.isfinite(p).all().item() for p in params[-1].values())
            opt.zero_grad(set_to_none=True)
            losses.append(float(loss.detach()))
    # Evaluation must not exchange counts or leave stale grouping for the next batch.
    before = len(handle.lookup_stats)
    # FSDP2 fp16 parameters also require autocast during validation, as in train.py.
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=fp16):
        net(x, y)
    assert len(handle.lookup_stats) == before
    valid = torch.tensor(int(finite and skipped == 0), device=device)
    dist.all_reduce(valid, op=dist.ReduceOp.MIN)
    return gradients, params, tied_equal, handle.report(), losses, bool(valid.item()), skipped


def run_checks(device, strategies=("ddp",), patterns=("repeated", "unique", "mixed"),
               cfg=None, mb=2, steps=3, strict_cpu=False):
    cfg = cfg or CONFIGS["tiny"]
    rows = []
    for strategy in strategies:
        for dtype in ("fp32", "fp16"):
            if strategy == "zero2" and device.type == "cpu" and dtype == "fp16":
                continue
            for accum in (1, 2):
                for pattern in patterns:
                    results = []
                    for coalesce in (False, True):
                        results.append(trajectory(cfg, device, coalesce, dtype, accum, pattern, strategy, mb, steps))
                        gc.collect()  # model -> forward closure -> handle -> DDP/model is a reference cycle
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                    ref, got = results
                    probes = [compare(r, g) for r, g in zip(ref[0], got[0])]
                    _, where = max(probes, key=lambda x: x[0])
                    perr = max((sum((g[n].double() - p.double()).square().sum() for n, p in r.items()) /
                                sum(p.double().square().sum() for p in r.values())).sqrt().item()
                               for r, g in zip(ref[1], got[1]))
                    if strict_cpu and dtype == "fp32":
                        for rs, gs in zip(ref[0], got[0]):
                            for n, t in rs.items():
                                torch.testing.assert_close(gs[n], t, rtol=1e-5, atol=1e-7)
                        for rs, gs in zip(ref[1], got[1]):
                            for n, t in rs.items():
                                torch.testing.assert_close(gs[n], t, rtol=1e-5, atol=1e-6)
                    tol = 1e-5 if dtype == "fp32" else 1e-3
                    errs = torch.tensor([e for e, _ in probes] + [perr], device=device, dtype=torch.float64)
                    dist.all_reduce(errs, op=dist.ReduceOp.MAX)
                    probe_errs, perr = errs[:-1].tolist(), errs[-1].item()
                    gerr = max(probe_errs)
                    passed = gerr <= tol and perr <= 1e-4 and ref[2] and got[2] and ref[5] and got[5]
                    row = dict(strategy=strategy, dtype=dtype, accum=accum, pattern=pattern,
                               grad_rel_err=gerr, grad_tol=tol, worst_param_rank0=where,
                               gradient_probe_rel_errors=probe_errs, gradient_probes_at_identical_weights=True,
                               optimizer_updates=steps,
                               param_rel_err=perr, param_tol=1e-4, tied_ranks_equal=got[2], passed=passed,
                               lookup_stats=got[3]["lookup_stats"], losses_reference=ref[4], losses_coalesced=got[4],
                               finite_and_all_updates_executed=ref[5] and got[5],
                               skipped_updates_reference=ref[6], skipped_updates_coalesced=got[6])
                    rows.append(row)
                    if dist.get_rank() == 0:
                        print(f"[check_coalescing] {strategy} {dtype} a{accum} {pattern}: "
                              f"grad {gerr:.3e} params {perr:.3e} ranks_equal={got[2]} "
                              f"{'PASS' if passed else 'FAIL'}", flush=True)
                    del ref, got, results  # release large CPU snapshots before the next realistic configuration
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--strategy", choices=("ddp", "zero2", "both"), default="both")
    p.add_argument("--model", choices=CONFIGS, default="tiny")
    p.add_argument("--patterns", default="repeated,unique,mixed")
    p.add_argument("--micro-batch", type=int, default=2)
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if a.device == "cuda":
        dev = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(dev)
        dist.init_process_group("nccl", device_id=dev, timeout=datetime.timedelta(minutes=5))
    else:
        dev = torch.device("cpu")
        torch.set_num_threads(1)
        dist.init_process_group("gloo", timeout=datetime.timedelta(minutes=5))
    if dist.get_world_size() != 4:
        raise ValueError("gate requires four ranks")
    edge_checks = lookup_edge_checks(dev)
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    strategies = ("ddp", "zero2") if a.strategy == "both" else (a.strategy,)
    rows = run_checks(dev, strategies, a.patterns.split(","), CONFIGS[a.model], a.micro_batch, a.steps)
    ok = all(r["passed"] for r in rows) and bool(rows)
    if dist.get_rank() == 0:
        from env.meta import collect_meta
        with open(a.out, "w") as f:
            json.dump(dict(kind="coalescing_gate", meta=collect_meta(), config=vars(a),
                           world=dist.get_world_size(), ok=ok, lookup_edge_checks=edge_checks, checks=rows), f, indent=1)
    dist.destroy_process_group()
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
