"""reorder/tail_split.py against stock DDP.

CPU, 4 gloo processes, tiny GPT (vocab 256, seq 32), one spawn for every config:
  - gradients after the first optimizer step's backward equal stock DDP's (rtol 1e-5, fp32) for lookup_mode
    allgather / dense / auto (both sides of the crossover), head_transport nccl (= the default group, gloo here) and
    nccl_sep (a second group), grad-accum 1 and 2; parameters after 3 AdamW steps equal stock's; W.grad is bitwise
    identical on every rank; DDP ignores both names of the tied weight
  - head_dtype=fp16 (lossy, like fp16_compress_hook): W.grad within 2e-3 norm-relative
  - train.run() with --model-transform and --trace-buckets: JSON carries the report and an ordered collective trace
Local GPU (single rank, NCCL world 1): fp16 autocast + GradScaler path vs the untransformed model, 1e-3 rel.
"""
import json
import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from reorder.tail_split import TailSplit, lookup_prefers_allgather
from train.model import CONFIGS, GPT, GPTConfig
from train.train import build_ddp, make_optimizer, parse_args, run

WORLD = 4
CFG = CONFIGS["tiny"]
# name: (lookup_mode, head_transport, accum, micro_batch, head_dtype)
CONFIGS_TS = {
    "ag_a1": ("allgather", "nccl", 1, 2, "fp32"),
    "ag_a2": ("allgather", "nccl", 2, 2, "fp32"),
    "dense_a1": ("dense", "nccl", 1, 2, "fp32"),
    "dense_a2": ("dense", "nccl", 2, 2, "fp32"),
    "ag_sep_a2": ("allgather", "nccl_sep", 2, 2, "fp32"),
    "auto_small": ("auto", "nccl", 1, 2, "fp32"),   # 2*32*4/2 = 128 < 256 -> allgather
    "auto_big": ("auto", "nccl_sep", 2, 8, "fp32"),  # 8*32*4/2 = 512 >= 256 -> dense
    "ag_h16": ("allgather", "nccl", 1, 2, "fp16"),
}
TIED = {"transformer.wte.weight", "lm_head.weight"}


def _port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _batch(cfg_i, step, micro, rank, mb):
    g = torch.Generator().manual_seed(1000 * cfg_i + 100 * step + 10 * micro + rank)
    t = torch.randint(0, CFG.vocab_size, (mb, CFG.block_size + 1), generator=g)
    return t[:, :-1], t[:, 1:]


def _opt(model):
    """AdamW as train.py, but eps 1e-6: the attention key bias has an exactly-zero true gradient (softmax shift
    invariance), so its gradient is fp32 noise (~1e-10) that differs with summation order, and eps=1e-8 Adam
    amplifies that noise into lr-sized parameter differences between any two correct implementations."""
    opt, _ = make_optimizer(model, 1e-3, torch.device("cpu"))
    for g in opt.param_groups:
        g["eps"] = 1e-6
    return opt


def _train(ddp, opt, cfg_i, rank, accum, mb, steps, on_first_grad):
    model = ddp.module
    for s in range(steps):
        for m in range(accum):
            x, y = _batch(cfg_i, s, m, rank, mb)
            ctx = ddp.no_sync() if m < accum - 1 else torch.enable_grad()
            with ctx:
                loss = ddp(x, y)[1]
                (loss / accum).backward()
        if s == 0:
            on_first_grad({n: p.grad.clone() for n, p in model.named_parameters()})
        opt.step()
        opt.zero_grad(set_to_none=True)
    return {n: p.detach().clone() for n, p in model.named_parameters()}


def _cpu_worker(rank, port, out_dir):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD)
    out = {}
    cpu = torch.device("cpu")
    for i, (name, (mode, transport, accum, mb, hd)) in enumerate(CONFIGS_TS.items()):
        res = {}
        torch.manual_seed(0)
        ref = GPT(CFG)
        ts = GPT(CFG)
        ts.load_state_dict(ref.state_dict())
        ref_ddp = build_ddp(ref, cpu, bucket_cap_mb=0.02)
        h = TailSplit(ts, dist.group.WORLD, head_transport=transport, lookup_mode=mode, head_dtype=hd)
        ts_ddp = build_ddp(ts, cpu, bucket_cap_mb=0.02)
        h.bind(ts_ddp)
        res["ignored"] = sorted(ts_ddp.parameters_to_ignore)
        res["ddp_has_W"] = any(p is ts.lm_head.weight for p in ts_ddp._module_parameters)
        res["p_ref"] = _train(ref_ddp, _opt(ref), i, rank, accum, mb, 3,
                              lambda g: res.__setitem__("g_ref", g))
        res["p_ts"] = _train(ts_ddp, _opt(ts), i, rank, accum, mb, 3,
                             lambda g: res.__setitem__("g_ts", g))
        res["report"] = h.report()
        out[name] = res
        dist.barrier()
    torch.save(out, os.path.join(out_dir, f"rank{rank}.pt"))
    dist.destroy_process_group()


@pytest.fixture(scope="module")
def cpu_results(tmp_path_factory):
    d = tmp_path_factory.mktemp("ts")
    mp.spawn(_cpu_worker, args=(_port(), str(d)), nprocs=WORLD, join=True)
    return [torch.load(d / f"rank{r}.pt") for r in range(WORLD)]


def _rel(a, b):
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


@pytest.mark.parametrize("name", list(CONFIGS_TS))
def test_cpu_matches_stock_ddp(cpu_results, name):
    mode, transport, accum, mb, hd = CONFIGS_TS[name]
    W = "transformer.wte.weight"
    for r, res in enumerate(cpu_results):
        got = res[name]
        assert set(got["ignored"]) == TIED and not got["ddp_has_W"]
        for n, g in got["g_ref"].items():
            if hd == "fp16" and n == W:
                assert _rel(got["g_ts"][n], g) < 2e-3, (r, n)
                continue
            torch.testing.assert_close(got["g_ts"][n], g, rtol=1e-5, atol=1e-7, msg=f"grad rank {r} {n}")
        if hd == "fp32":
            for n, p in got["p_ref"].items():
                torch.testing.assert_close(got["p_ts"][n], p, rtol=1e-5, atol=1e-6, msg=f"param rank {r} {n}")
        # identical gradient bits on every rank (deterministic finalize)
        assert torch.equal(got["g_ts"][W], cpu_results[0][name]["g_ts"][W])
        assert torch.equal(got["p_ts"][W], cpu_results[0][name]["p_ts"][W])
        c = got["report"]["counts"]
        assert c["sync_steps"] == 3 and c["micro_steps"] == 3 * accum
        want = mode if mode != "auto" else ("allgather" if lookup_prefers_allgather(mb * CFG.block_size, WORLD,
                                                                                    CFG.vocab_size) else "dense")
        assert c[want] == 3 and c["allgather" if want == "dense" else "dense"] == 0
    if name == "auto_big":
        assert cpu_results[0][name]["report"]["counts"]["dense"] == 3


def test_cpu_pipe_not_implemented():
    torch.manual_seed(0)
    with pytest.raises(NotImplementedError):
        TailSplit(GPT(CFG), None, head_transport="cpu_pipe")


def _run_worker(rank, port, out_dir, accum):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD)
    run(parse_args(["--model", "tiny", "--device", "cpu", "--precision", "fp32", "--micro-batch", "2",
                    "--grad-accum", str(accum), "--warmup", "3", "--windows", "1", "--window-steps", "2",
                    "--trace-buckets", "2", "--bucket-cap-mb", "0.02", "--threads", "1",
                    "--model-transform", "reorder.tail_split:apply",
                    "--model-transform-arg", "head_transport=nccl_sep", "--model-transform-arg", "lookup_mode=auto",
                    "--out", os.path.join(out_dir, "ts.json")]))
    dist.destroy_process_group()


def test_train_run_with_transform_and_trace(tmp_path):
    mp.spawn(_run_worker, args=(_port(), str(tmp_path), 2), nprocs=WORLD, join=True)
    res = json.loads((tmp_path / "ts.json").read_text())
    assert res["model_transform"] == "reorder.tail_split:apply"
    assert res["config"]["model_transform_kv"] == {"head_transport": "nccl_sep", "lookup_mode": "auto"}
    rep = res["model_transform_report"]
    assert rep["head_transport"] == "nccl_sep" and rep["counts"]["sync_steps"] == 3 + 2 + 2
    assert res["timeline_problems"] == []
    assert all("wte" not in b["layers"] for b in res["timeline_rank0"][-1]["buckets"])  # W is in no bucket
    assert len(rep["trace"]) == 2
    for t in rep["trace"]:
        assert t["mode"] == "allgather"
        assert 0 <= t["head_bwd_start_ms"] <= t["head_launch_ms"] <= t["head_done_ms"] <= t["finalize_end_ms"]
        assert t["head_launch_ms"] <= t["lookup_bwd_start_ms"] <= t["lookup_launch_ms"] <= t["lookup_done_ms"] \
            <= t["finalize_end_ms"]


# -- local GPU: fp16 autocast + GradScaler ---------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available() or not dist.is_nccl_available(), reason="needs CUDA + NCCL")
def test_gpu_fp16_autocast_matches_stock():
    dev = torch.device("cuda", 0)
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{_port()}", rank=0, world_size=1)
    try:
        cfg = GPTConfig(n_layer=2, n_head=4, n_embd=128, vocab_size=1024, block_size=128)
        torch.manual_seed(0)
        ref = GPT(cfg).to(dev)
        ts = GPT(cfg).to(dev)
        ts.load_state_dict(ref.state_dict())
        ref_ddp = build_ddp(ref, dev)
        h = TailSplit(ts, dist.group.WORLD, head_transport="nccl_sep", lookup_mode="allgather")
        ts_ddp = build_ddp(ts, dev)
        h.bind(ts_ddp)
        g = torch.Generator(device=dev).manual_seed(3)
        batches = [torch.randint(0, cfg.vocab_size, (4, cfg.block_size + 1), device=dev, generator=g)
                   for _ in range(6)]

        def grads(ddp, accum, bs):
            for m in range(accum):
                t = bs[m]
                ctx = ddp.no_sync() if m < accum - 1 else torch.enable_grad()
                with ctx:
                    with torch.autocast("cuda", dtype=torch.float16):
                        loss = ddp(t[:, :-1], t[:, 1:])[1]
                    (loss * 1024.0 / accum).backward()
            out = {n: p.grad.clone() for n, p in ddp.module.named_parameters()}
            ddp.module.zero_grad(set_to_none=True)
            return out

        for accum in (1, 2):
            a, b = grads(ref_ddp, accum, batches), grads(ts_ddp, accum, batches)
            for n in a:
                assert a[n].dtype == b[n].dtype == torch.float32
                assert _rel(b[n], a[n]) < 1e-3, (accum, n, _rel(b[n], a[n]))
                torch.testing.assert_close(b[n], a[n], rtol=1e-3, atol=1e-3 * a[n].abs().max().item())

        # GradScaler + AdamW for a few steps, head all-reduce in fp16: runs, finite, close to stock
        for hd_model, hd_ddp in ((ref, ref_ddp), (ts, ts_ddp)):
            opt, _ = make_optimizer(hd_model, 1e-3, dev)
            scaler = torch.amp.GradScaler("cuda")
            for t in batches[:3]:
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = hd_ddp(t[:, :-1], t[:, 1:])[1]
                scaler.scale(loss).backward()
                assert all(torch.isfinite(p.grad).all() for p in hd_model.parameters())
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
        for (n, p), q in zip(ref.named_parameters(), ts.parameters()):
            assert _rel(q.detach(), p.detach()) < 1e-3, n

        torch.manual_seed(0)
        m16 = GPT(cfg).to(dev)
        h16 = TailSplit(m16, dist.group.WORLD, head_dtype="fp16")
        d16 = build_ddp(m16, dev)
        h16.bind(d16)
        torch.manual_seed(0)
        mref = GPT(cfg).to(dev)
        a, b = grads(build_ddp(mref, dev), 1, batches), grads(d16, 1, batches)
        assert _rel(b["transformer.wte.weight"], a["transformer.wte.weight"]) < 2e-3

        torch.manual_seed(0)
        ml16 = GPT(cfg).to(dev)
        hl16 = TailSplit(ml16, dist.group.WORLD, lookup_dtype="fp16")
        dl16 = build_ddp(ml16, dev)
        hl16.bind(dl16)
        c = grads(dl16, 1, batches)
        assert c["transformer.wte.weight"].dtype == torch.float32
        assert _rel(c["transformer.wte.weight"], a["transformer.wte.weight"]) < 2e-3
    finally:
        dist.destroy_process_group()
