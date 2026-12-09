"""Tests for train/phase_hooks.py: bucket routing by index and numerical equivalence to fp16/fp32 baseline hooks.

Multi-rank tests run 4 CPU gloo processes in a single spawn (CTA options are no-ops under gloo); optional 1-rank GPU
test exercises the ProcessGroupNCCL.Options path.
"""
import json
import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from train import baseline_hooks, phase_hooks
from train.model import CONFIGS, GPT
from train.train import build_ddp, install_hook, parse_args, run

WORLD, B = 4, 2
CFG = CONFIGS["tiny"]


def _port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _batch(step, rank):
    g = torch.Generator().manual_seed(100 * step + rank)
    t = torch.randint(0, CFG.vocab_size, (B, CFG.block_size + 1), generator=g)
    return t[:, :-1], t[:, 1:]


def test_parse_ctas_and_kv():
    assert phase_hooks.parse_ctas(None) == (None, None)
    assert phase_hooks.parse_ctas("default") == (None, None)
    assert phase_hooks.parse_ctas(4) == (4, None)
    assert phase_hooks.parse_ctas("4,32") == (4, 32)
    assert phase_hooks.parse_ctas("none:16") == (None, 16)
    assert phase_hooks.parse_ctas((8, 32)) == (8, 32)
    kv = phase_hooks.parse_kv({"late_buckets": "2", "early_ctas": "default", "late_ctas": "8,32"})
    assert kv == {"late_buckets": 2, "early_ctas": (None, None), "late_ctas": (8, 32), "dtype": "fp16"}
    with pytest.raises(ValueError):
        phase_hooks.parse_kv({"bogus": "1"})


def _cpu_worker(rank, port, out_dir):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD)
    cpu = torch.device("cpu")
    out = {}

    def run_steps(hook_spec, hook_args=(), steps=4):
        torch.manual_seed(0)
        model = GPT(CFG)
        ddp = build_ddp(model, cpu, bucket_cap_mb=0.02)
        args = parse_args(["--hook", hook_spec, *(x for kv in hook_args for x in ("--hook-arg", kv))])
        sh = (
            phase_hooks.fp16(dist.group.WORLD, args) if hook_spec == "train.phase_hooks:fp16" else
            phase_hooks.fp32(dist.group.WORLD, args) if hook_spec == "train.phase_hooks:fp32" else
            baseline_hooks.fp16(dist.group.WORLD, args) if hook_spec == "train.baseline_hooks:fp16" else None
        )
        if sh is not None:
            ddp.register_comm_hook(*sh)
        step_routes = []
        grads = []
        for s in range(steps):
            model.zero_grad(set_to_none=True)
            x, y = _batch(s, rank)
            _, loss = ddp(x, y)
            loss.backward()
            grads.append({n: p.grad.clone() for n, p in model.named_parameters()})
            if sh is not None and isinstance(sh[0], phase_hooks.PhaseState):
                step_routes.append(list(sh[0].last_step_routes))
        state = sh[0] if sh is not None else None
        meta = None
        if isinstance(state, phase_hooks.PhaseState):
            meta = {
                "n_buckets": state.n_buckets,
                "early_ctas": state.early_ctas,
                "late_ctas": state.late_ctas,
                "counts": dict(state.counts),
                "step_routes": step_routes,
                "distinct_pgs": state.pg_early is not state.pg_late and state.pg_early is not dist.group.WORLD,
            }
        return grads, meta

    ref_fp16, _ = run_steps("train.baseline_hooks:fp16")
    ref_fp32, _ = run_steps("stock")
    out["ref_fp16"] = ref_fp16
    out["ref_fp32"] = ref_fp32

    for k in (0, 1, 2, 4):
        g, m = run_steps(
            "train.phase_hooks:fp16",
            hook_args=(f"late_buckets={k}", "early_ctas=default", "late_ctas=4,32"),
        )
        out[f"fp16_k{k}"] = {"grads": g, "meta": m}

    g32, m32 = run_steps(
        "train.phase_hooks:fp32",
        hook_args=("late_buckets=2", "early_ctas=2,8", "late_ctas=8"),
    )
    out["fp32_k2"] = {"grads": g32, "meta": m32}

    if rank == 0:
        os.makedirs(out_dir, exist_ok=True)
    dist.barrier()
    run(parse_args([
        "--model", "tiny", "--device", "cpu", "--precision", "fp32", "--micro-batch", "2",
        "--warmup", "3", "--windows", "1", "--window-steps", "2", "--trace-buckets", "2",
        "--bucket-cap-mb", "0.02", "--threads", "1",
        "--hook", "train.phase_hooks:fp16",
        "--hook-arg", "late_buckets=2", "--hook-arg", "early_ctas=default", "--hook-arg", "late_ctas=4,32",
        "--out", os.path.join(out_dir, "train_phase.json"),
    ]))
    torch.save(out, os.path.join(out_dir, f"rank{rank}.pt"))
    dist.destroy_process_group()


@pytest.fixture(scope="module")
def cpu_results(tmp_path_factory):
    d = tmp_path_factory.mktemp("phase_hooks")
    mp.spawn(_cpu_worker, args=(_port(), str(d)), nprocs=WORLD, join=True)
    return d, [torch.load(d / f"rank{r}.pt") for r in range(WORLD)]


@pytest.mark.parametrize("k", [0, 1, 2, 4])
def test_phase_fp16_matches_baseline_and_routes_buckets(cpu_results, k):
    _, ranks = cpu_results
    for r, data in enumerate(ranks):
        ref = data["ref_fp16"]
        got = data[f"fp16_k{k}"]["grads"]
        meta = data[f"fp16_k{k}"]["meta"]
        assert meta["distinct_pgs"]
        assert meta["early_ctas"] == (None, None)
        assert meta["late_ctas"] == (4, 32)
        n_b = meta["n_buckets"]
        assert n_b >= 4, f"expected >=4 buckets with bucket_cap_mb=0.02, got {n_b}"
        assert meta["counts"]["steps"] == 4
        # Steady-state steps (steps 2 and 3, after DDP's bucket rebuild at step 1 learned n_buckets):
        for s in (2, 3):
            routes = meta["step_routes"][s]
            assert [idx for idx, _ in routes] == list(range(n_b))
            want = [("late" if idx >= n_b - k else "early") for idx in range(n_b)]
            assert [tag for _, tag in routes] == want, (r, k, s, routes)
        # On every step (incl. step 0 and step 1), the final bucket (is_last) routes to late iff k >= 1
        for s in range(4):
            assert meta["step_routes"][s][-1][1] == ("late" if k >= 1 else "early")
        # Numerical equivalence to train.baseline_hooks:fp16 across all steps and all parameters
        for s in range(4):
            for name, g_ref in ref[s].items():
                torch.testing.assert_close(got[s][name], g_ref, rtol=0, atol=0, msg=f"rank {r} step {s} {name}")


def test_phase_fp32_matches_stock_and_train_cli(cpu_results):
    d, ranks = cpu_results
    for r, data in enumerate(ranks):
        ref = data["ref_fp32"]
        got = data["fp32_k2"]["grads"]
        meta = data["fp32_k2"]["meta"]
        assert meta["early_ctas"] == (2, 8) and meta["late_ctas"] == (8, 32)
        n_b = meta["n_buckets"]
        for s in (2, 3):
            routes = meta["step_routes"][s]
            assert [tag for _, tag in routes] == [("late" if i >= n_b - 2 else "early") for i in range(n_b)]
        for s in range(4):
            for name, g_ref in ref[s].items():
                torch.testing.assert_close(got[s][name], g_ref, rtol=1e-5, atol=1e-7, msg=f"rank {r} step {s} {name}")

    res = json.loads((d / "train_phase.json").read_text())
    assert res["status"] == "ok"
    assert res["derived"]["hook_used"] == "train.phase_hooks:fp16"
    assert res["config"]["hook_kv"] == {"late_buckets": "2", "early_ctas": "default", "late_ctas": "4,32"}
    assert res["timeline_problems"] == []
    assert res["timeline_rank0"][-1]["n_buckets"] >= 4


@pytest.mark.skipif(not torch.cuda.is_available() or not dist.is_nccl_available(), reason="needs CUDA + NCCL")
def test_gpu_nccl_options_and_equivalence():
    dev = torch.device("cuda", 0)
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{_port()}", rank=0, world_size=1)
    try:
        torch.manual_seed(0)
        m1 = GPT(CFG).to(dev)
        m2 = GPT(CFG).to(dev)
        m2.load_state_dict(m1.state_dict())
        d1 = build_ddp(m1, dev, bucket_cap_mb=0.02)
        d2 = build_ddp(m2, dev, bucket_cap_mb=0.02)
        install_hook(d1, "train.baseline_hooks:fp16", dist.group.WORLD)
        args = parse_args(["--hook", "train.phase_hooks:fp16",
                           "--hook-arg", "late_buckets=2", "--hook-arg", "early_ctas=2,16", "--hook-arg", "late_ctas=4,32"])
        st, hk = phase_hooks.fp16(dist.group.WORLD, args)
        d2.register_comm_hook(st, hk)
        x, y = _batch(0, 0)
        x, y = x.to(dev), y.to(dev)
        for _ in range(3):
            m1.zero_grad(set_to_none=True)
            m2.zero_grad(set_to_none=True)
            d1(x, y)[1].backward()
            d2(x, y)[1].backward()
        for (n, p1), p2 in zip(m1.named_parameters(), m2.parameters()):
            torch.testing.assert_close(p2.grad, p1.grad, rtol=0, atol=0, msg=n)
        assert st.n_buckets >= 4
        assert [t for _, t in st.last_step_routes] == [("late" if i >= st.n_buckets - 2 else "early")
                                                       for i in range(st.n_buckets)]
    finally:
        dist.destroy_process_group()
