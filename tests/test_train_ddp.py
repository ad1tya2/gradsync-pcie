"""Multi-rank logic of train/ on CPU: 4 gloo processes, tiny GPT (2 layers, width 64, vocab 256, seq 32).

- stock DDP (built-in, Python hook, traced Python hook, plug-in factory), gradient_as_bucket_view off/on: gradients
  equal single-process gradients on the concatenated batch (rtol 1e-5, fp32)
- noop hook and the full train.run() loop (timing windows, bucket trace) run and write a sane JSON
- bucket timeline: ready <= launch <= done per bucket, several buckets, names map to layers
CUDA-event parts are covered by tests/test_train_gpu.py.
"""
import json
import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from train.bucket_trace import BucketTracer
from train.model import CONFIGS, GPT
from train.train import build_ddp, install_hook, parse_args, run

WORLD, B = 4, 2
CFG = CONFIGS["tiny"]


def _port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _batch():
    g = torch.Generator().manual_seed(7)
    t = torch.randint(0, CFG.vocab_size, (WORLD * B, CFG.block_size + 1), generator=g)
    return t[:, :-1], t[:, 1:]


def plugin_factory(process_group, args):
    """Example plug-in hook factory: the stock all-reduce."""
    from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
    return process_group, default_hooks.allreduce_hook


def _init(rank, port):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=WORLD)


def _grad_worker(rank, port, out_dir, hook, gabv):
    _init(rank, port)
    torch.manual_seed(0)
    model = GPT(CFG)
    ddp = build_ddp(model, torch.device("cpu"), bucket_cap_mb=0.02, grad_as_bucket_view=gabv)
    tracer = None
    if hook == "traced":
        tracer, hook = BucketTracer(model, "cpu"), "stock"
    elif hook == "plugin":
        hook = f"{__name__}:plugin_factory"
    install_hook(ddp, hook, dist.group.WORLD, tracer)
    x, y = _batch()
    x, y = x[rank * B:(rank + 1) * B], y[rank * B:(rank + 1) * B]
    rows = []
    for _ in range(3):  # past DDP's bucket rebuild after iteration 1
        model.zero_grad(set_to_none=True)
        if tracer:
            tracer.begin_step()
        _, loss = ddp(x, y)
        loss.backward()
        if tracer:
            rows.append(tracer.end_step())
    torch.save({"grads": {n: p.grad.clone() for n, p in model.named_parameters()}, "rows": rows},
               os.path.join(out_dir, f"rank{rank}.pt"))
    dist.destroy_process_group()


def _reference_grads():
    torch.manual_seed(0)
    model = GPT(CFG)
    x, y = _batch()
    _, loss = model(x, y)  # mean over all WORLD*B sequences == DDP's average of per-rank means
    loss.backward()
    return {n: p.grad for n, p in model.named_parameters()}


@pytest.mark.parametrize("hook,gabv", [("stock", False), ("stock", True), ("stock-py", False),
                                       ("traced", False), ("traced", True), ("plugin", False)])
def test_stock_matches_single_process(tmp_path, hook, gabv):
    mp.spawn(_grad_worker, args=(_port(), str(tmp_path), hook, gabv), nprocs=WORLD, join=True)
    ref = _reference_grads()
    for r in range(WORLD):
        got = torch.load(tmp_path / f"rank{r}.pt")
        for n, g in ref.items():
            torch.testing.assert_close(got["grads"][n], g, rtol=1e-5, atol=1e-7, msg=f"rank {r} {n}")
        if hook == "traced":
            _check_timeline(got["rows"][-1])


def _check_timeline(row):
    bs = row["buckets"]
    assert row["n_buckets"] == len(bs) > 1, "bucket_cap_mb=0.02 should give several buckets"
    names = [n for b in bs for n in b["params"]]
    assert len(names) == len(set(names)) == sum(1 for _ in GPT(CFG).parameters())
    assert sum(1 for b in bs if b["is_last"]) == 1
    for b in bs:
        assert 0 <= b["ready_first_ms"] <= b["ready_ms"] <= b["launch_ms"] <= b["done_ms"] <= row["step_ms"], b
        assert b["bytes"] > 0 and b["layers"]
    assert row["backward_end_ms"] == max(b["ready_ms"] for b in bs)
    assert row["tail_ms"] is not None and row["tail_ms"] >= 0


def _run_worker(rank, port, out_dir, hook, extra=()):
    _init(rank, port)
    run(parse_args(["--model", "tiny", "--device", "cpu", "--precision", "fp32", "--micro-batch", "2",
                    "--warmup", "3", "--windows", "2", "--window-steps", "2", "--trace-buckets", "2",
                    "--bucket-cap-mb", "0.02", "--hook", hook, "--threads", "1",
                    "--out", os.path.join(out_dir, f"{hook}.json"), *extra]))
    dist.destroy_process_group()


def test_run_loop_fineweb_source(tmp_path, monkeypatch):
    """--data fineweb reads $PAIA_DATA_DIR/fineweb_edu_gpt2/train.bin and records the dataset meta."""
    d = tmp_path / "fineweb_edu_gpt2"
    d.mkdir()
    (torch.arange(4000) % CFG.vocab_size).numpy().astype("<u2").tofile(d / "train.bin")
    (d / "meta.json").write_text(json.dumps({"params": {"dtype": "uint16"}, "source": "fake", "splits": {}}))
    monkeypatch.setenv("PAIA_DATA_DIR", str(tmp_path))  # inherited by the spawned ranks
    mp.spawn(_run_worker, args=(_port(), str(tmp_path), "noop", ["--data", "fineweb"]), nprocs=WORLD, join=True)
    res = json.loads((tmp_path / "noop.json").read_text())
    assert res["status"] == "ok" and res["derived"]["data"].startswith("fineweb (")
    assert res["derived"]["data_meta"]["source"] == "fake"


def test_loss_log_and_val(tmp_path, monkeypatch):
    """--loss-log: one rank-mean loss per step (warmup + windows + traced); --val-batches reads val.bin beside train.bin."""
    d = tmp_path / "fineweb_edu_gpt2"
    d.mkdir()
    for name in ("train.bin", "val.bin"):
        (torch.arange(4000) % CFG.vocab_size).numpy().astype("<u2").tofile(d / name)
    (d / "meta.json").write_text(json.dumps({"params": {"dtype": "uint16"}, "source": "fake", "splits": {}}))
    monkeypatch.setenv("PAIA_DATA_DIR", str(tmp_path))
    mp.spawn(_run_worker, args=(_port(), str(tmp_path), "stock", ["--data", "fineweb", "--loss-log", "--val-batches", "2"]),
             nprocs=WORLD, join=True)
    res = json.loads((tmp_path / "stock.json").read_text())
    assert len(res["loss_curve"]) == 3 + 2 * 2 + 2
    assert all(0 < x < 20 for x in res["loss_curve"])
    assert 0 < res["val_loss"] < 20


@pytest.mark.parametrize("hook", ["noop", "stock"])
def test_run_loop_and_timeline(tmp_path, hook):
    mp.spawn(_run_worker, args=(_port(), str(tmp_path), hook), nprocs=WORLD, join=True)
    res = json.loads((tmp_path / f"{hook}.json").read_text())
    assert res["status"] == "ok" and res["meta"]["hostname"]
    assert res["derived"]["hook_used"] == ("noop" if hook == "noop" else "stock-py")  # tracer wraps stock
    assert len(res["ranks"]) == WORLD and all(len(r["window_ms"]) == 2 for r in res["ranks"])
    assert res["step_ms"]["median"] > 0
    assert res["timeline_problems"] == []
    assert len(res["timeline_rank0"]) == 2
    _check_timeline(res["timeline_rank0"][-1])
