"""bench/split_transport.py: split-point logic (CPU), and the full pass on 4 processes sharing
GPU 0 over gloo (the 'NCCL' head runs on the gloo default group here). Correctness only, never timing."""
import json
import os
import sys
import types

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from bench import split_transport as S

WORLD = 4


def test_split_point_aligned_and_exact_ends():
    for es in (2, 4):
        align = 256 // es
        for n in (5, 1000, 1_000_003, 64 * (1 << 20) // es):
            assert S.split_point(n, 1.0, es) == n and S.split_point(n, 0.0, es) == 0
            for f in (0.85, 0.7, 0.55, 0.4):
                k = S.split_point(n, f, es)
                assert 0 <= k <= n and k % align == 0
                if n > 100 * align:
                    assert abs(k / n - f) < 1e-3


def test_rotate():
    assert S.rotate(("a", "b", "c"), 4) == ["b", "c", "a"]


# ---------------------------------------------------------------- 4 processes on GPU 0

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available() or not sys.platform.startswith("linux"),
                               reason="needs CUDA and /dev/shm")


def _ipc_supported():
    try:
        torch.cuda.Event(interprocess=True).ipc_handle()
        return True
    except Exception:  # noqa: BLE001
        return False


def _ctx(rank, init_file):
    from bench import routes as R
    from bench.kernels import build
    torch.cuda.set_device(0)
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=WORLD)
    ctx = R.Ctx(types.SimpleNamespace(numa="default"))
    ctx.allowed_cpus = len(os.sched_getaffinity(0))
    build(rank, ctx.gloo)
    return ctx


def _args(out, routes, extra=()):
    a = S.add_args(__import__("argparse").ArgumentParser()).parse_args(
        ["--out", out, "--routes", routes, "--chunk-mb", "0.25", "--pipe-chunk-mb", "0.25", "--cpu-threads", "4",
         "--reps", "2", "--warmup", "1", "--fractions", "1.0,0.7,0.0", "--sizes", "0.3,0.5", *extra])
    a.head_group = None
    return a


def _pass_worker(rank, init_file, out, routes, contended):
    ctx = _ctx(rank, init_file)
    extra = ("--contended", "--contend-fractions", "1.0,0.7", "--gemm-dim", "256", "--gemm-alone", "4",
             "--min-gemms", "3", "--sizes", "0.5") if contended else ()
    doc = S.run_pass(ctx, _args(out, routes, extra), log=lambda s: None)
    rows = doc["contended"] if contended else doc["results"]
    assert rows and all(r["numerics"]["ok"] for r in rows), [r["numerics"] for r in rows if not r["numerics"]["ok"]]
    if not contended:
        names = {r["route"] for r in rows}
        assert names == {S.NCCL_LABEL} | set(routes.split(","))
        for r in rows:
            if 0 < r["f_req"] < 1:
                assert r["nh"] % (256 // r["es"]) == 0 and 0 < r["nh"] < r["n"]
        mid = [r for r in rows if 0 < r["f_req"] < 1]
        assert {r["part"] for r in mid} == set(S.PARTS)
        assert all(r["head_done_ms"] and r["tail_done_ms"] for r in mid if r["part"] == "both")
        assert all(len(r["rep_max_ms"]) == 2 for r in rows)
    dist.destroy_process_group()


def _route_names():
    names = ["cpu_reduce_pipe_t4_ch0.25"]
    if _ipc_supported():
        names.insert(0, "ce_staged_ch0.25")
    return ",".join(names)


@needs_gpu
def test_split_contended_4proc_one_gpu(tmp_path):
    out = str(tmp_path / "c")
    mp.spawn(_pass_worker, args=(str(tmp_path / "init"), out, "cpu_reduce_pipe_t4_ch0.25", True), nprocs=WORLD,
             join=True)
    doc = json.load(open(os.path.join(out, "split_contended_fp32.json")))
    assert {r["f_req"] for r in doc["contended"]} == {1.0, 0.7}


def _bad_tail_worker(rank, init_file):
    from bench import routes as R
    ctx = _ctx(rank, init_file)
    inner = R.CpuReducePipelinedRoute(ctx, threads_total=4, chunk_mb=0.25)
    orig = inner.run

    def broken():
        orig()
        inner.buf.add_(1.0)  # corrupt the tail after a correct reduction

    inner.run = broken
    n = 200_000
    x = R.make_input(ctx, n, torch.float32, 1)
    ref = R.nccl_reference(x)
    sp = S.SplitRoute(ctx, inner, 0.85)
    sp.setup(n, torch.float32)
    res = S.measure(ctx, sp, x, ref, S.PARTS, reps=1, warmup=0, tol=R.TOL["fp32"])
    assert not res["both"]["numerics"]["ok"] and not res["tail"]["numerics"]["ok"]
    assert res["head"]["numerics"]["ok"] and res["head"]["numerics"]["tail_err"] is None
    assert res["both"]["numerics"]["head_err"] <= R.TOL["fp32"]
    sp.teardown()
    inner.close()
    dist.destroy_process_group()


@needs_gpu
def test_bad_tail_is_marked_not_raised(tmp_path):
    mp.spawn(_bad_tail_worker, args=(str(tmp_path / "init"),), nprocs=WORLD, join=True)


