"""Single-GPU correctness checks of the copy-route CUDA pieces (any sm_75+ GPU). Never timing.

Skips cleanly when CUDA is unavailable, when the extension cannot build (needs ninja and an nvcc matching torch's
CUDA major), and when
CUDA IPC events are unavailable (the 4-process ce_staged test needs them).
"""
import platform
import sys
import types

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")

WORLD = 4


@pytest.fixture(scope="module")
def ext():
    from bench.kernels import ext as get
    try:
        return get()
    except Exception as e:  # noqa: BLE001 - report why
        pytest.skip(f"extension build failed locally ({type(e).__name__}: {str(e).splitlines()[0][:200]})")


def test_add_kernel(ext):
    from bench.selftest import check_kernels
    assert check_kernels(torch.device("cuda", 0))


def test_registered_memcpy_and_zero_copy(ext):
    from bench.selftest import check_registered_copies
    try:
        res = check_registered_copies(torch.device("cuda", 0))
    except RuntimeError as e:
        if "cudaHostRegister" in str(e):
            pytest.skip(f"cudaHostRegister unsupported here: {e}")
        raise
    # copies above are already verified through the device pointer; UVA aliasing (dev == host) holds on native
    # Linux but not under WSL2, where registered memory gets a separate device address
    if "microsoft" not in platform.release().lower():
        assert res["dev_ptr_equals_host_ptr"]


def test_ring_copies(ext):
    from bench.selftest import check_ring_copies
    assert check_ring_copies(torch.device("cuda", 0))


# ---------------------------------------------------------------- 4 processes sharing GPU 0 (gloo, no NCCL)

def _ipc_supported():
    try:
        torch.cuda.Event(interprocess=True).ipc_handle()
        return True
    except Exception:  # noqa: BLE001
        return False


def _route_worker(rank, init_file, route_name, n, dtype_name):
    from bench import routes as R
    from bench.kernels import build
    torch.cuda.set_device(0)
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=WORLD)
    ctx = R.Ctx(types.SimpleNamespace(numa="default"))
    build(rank, ctx.gloo)
    dtype = R.DTYPES[dtype_name]
    cls, params = {"ce": (R.CeStagedRoute, {"chunk_mb": 0.25}), "cpu": (R.CpuReduceRoute, {"threads_total": 4}),
                   "cpupipe": (R.CpuReducePipelinedRoute, {"threads_total": 4, "chunk_mb": 0.25})}[route_name]
    route = cls(ctx, **params)
    x = R.make_input(ctx, n, dtype, 1)
    ref = x.float().cpu()
    dist.all_reduce(ref, group=ctx.gloo)
    route.setup(n, dtype)
    for _ in range(2):  # twice: the second run must use fresh events/flags (seq 2), not the first run's
        R.run_once(ctx, route, x)
        err = R.rel_err(route.output().float().cpu(), ref)
        assert err <= R.TOL[dtype_name], f"rank {rank} {route_name} n={n}: err {err}"
    route.teardown()
    route.close()
    dist.destroy_process_group()


def _ring_worker(rank, init_file):
    from bench import routes as R
    from bench.kernels import build
    from bench.selftest import check_ring_handoff
    torch.cuda.set_device(0)
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=WORLD)
    ctx = R.Ctx(types.SimpleNamespace(numa="default"))
    build(rank, ctx.gloo)
    res = check_ring_handoff(ctx)
    assert res["ok"]
    print(f"rank {rank}: control run without event wait saw stale data: {res['control_saw_stale']}", flush=True)
    dist.destroy_process_group()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs /dev/shm")
def test_ring_handoff_4proc_one_gpu(ext, tmp_path):
    if not _ipc_supported():
        pytest.skip("CUDA IPC events unsupported")
    mp.spawn(_ring_worker, args=(str(tmp_path / "init"),), nprocs=WORLD, join=True)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs /dev/shm")
@pytest.mark.parametrize("route_name,n,dtype_name", [("ce", 1_000_003, "fp32"), ("ce", 300_000, "fp16"),
                                                     ("ce", 5, "fp32"), ("cpu", 1_000_003, "fp32"),
                                                     ("cpupipe", 1_000_003, "fp32"), ("cpupipe", 300_000, "fp16"),
                                                     ("cpupipe", 5, "fp32")])
def test_reduction_routes_4proc_one_gpu(ext, tmp_path, route_name, n, dtype_name):
    if route_name == "ce" and not _ipc_supported():
        pytest.skip("CUDA IPC events unsupported")
    mp.spawn(_route_worker, args=(str(tmp_path / "init"), route_name, n, dtype_name), nprocs=WORLD, join=True)


def _allgather_worker(rank, init_file, n):
    """allgather_nccl on the default group (gloo here, NCCL on GPUs): bit-exact check and the size convention."""
    from bench import routes as R
    torch.cuda.set_device(0)
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=WORLD)
    ctx = R.Ctx(types.SimpleNamespace(numa="default"))
    route = R.NcclAllGatherRoute(ctx)
    x = R.make_input(ctx, n, torch.float32, 1)
    route.setup(n, torch.float32)
    num = R.check_numerics(ctx, "allgather_nccl", route, x, None, "fp32")
    assert num["max_err"] == 0.0 and route.output().numel() == WORLD * n
    rep_max, rep_ranks, phases = R.time_route(ctx, route, x, reps=2, warmup=1)
    row = R.summarize("allgather_nccl", route, n * 4, "fp32", "default", rep_max, rep_ranks, phases, num, 2, 1)
    assert row["output_bytes"] == WORLD * n * 4 and row["busbw_GBps"] == row["algbw_GBps"] * (WORLD - 1) / WORLD
    route.teardown()
    dist.destroy_process_group()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs /dev/shm")
def test_allgather_route_4proc_one_gpu(tmp_path):
    mp.spawn(_allgather_worker, args=(str(tmp_path / "init"), 100_003), nprocs=WORLD, join=True)


def _pipe_latency_worker(rank, init_file, q):
    """Median time of cpu_reduce_t4 and cpu_reduce_pipe_t4_ch0.25 at 1 MB fp32 (4 ranks on one GPU)."""
    import statistics
    from bench import routes as R
    from bench.kernels import build
    torch.cuda.set_device(0)
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=WORLD)
    ctx = R.Ctx(types.SimpleNamespace(numa="default"))
    build(rank, ctx.gloo)
    n = (1 << 20) // 4
    x = R.make_input(ctx, n, torch.float32, 1)
    out = {}
    for name, cls, params in (("cpu", R.CpuReduceRoute, {"threads_total": 4}),
                              ("pipe", R.CpuReducePipelinedRoute, {"threads_total": 4, "chunk_mb": 0.25})):
        route = cls(ctx, **params)
        route.setup(n, torch.float32)
        ts = []
        for i in range(13):
            t = R.run_once(ctx, route, x)
            ts.append(max(ctx.gather(t)))
        out[name] = statistics.median(ts[3:])
        route.teardown()
        route.close()
    if rank == 0:
        q.put(out)
    dist.destroy_process_group()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs /dev/shm")
def test_pipelined_cpu_reduce_has_no_latency_floor(ext, tmp_path):
    """The pipelined cpu_reduce must not be GIL-bound: flags are posted from the waiting thread itself
    (Flags.wait(spin=...)), not a helper thread. Loose bound (3x + 2 ms); not a timing."""
    ctx = mp.get_context("spawn")
    q = ctx.SimpleQueue()
    mp.spawn(_pipe_latency_worker, args=(str(tmp_path / "init"), q), nprocs=WORLD, join=True)
    t = q.get()
    print(f"1 MB fp32, 4 ranks on one GPU: cpu_reduce {t['cpu']:.3f} ms, pipelined {t['pipe']:.3f} ms")
    assert t["pipe"] <= 3 * t["cpu"] + 2.0, t


def _copy_worker(rank, init_file, params, n):
    from bench import routes as R
    from bench.kernels import build
    torch.cuda.set_device(0)
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=WORLD)
    ctx = R.Ctx(types.SimpleNamespace(numa="default"))
    build(rank, ctx.gloo)
    route = R.CopyRoute(ctx, mode="conc", **params)
    x = R.make_input(ctx, n, torch.float32, 1)
    route.setup(n, torch.float32)
    for _ in range(2):
        R.run_once(ctx, route, x)
        assert route.check() == 0.0, f"rank {rank} {params}: copy check failed"
    pages, ok = R.placement(ctx, route)
    assert all("host" in p["pages"] for p in pages)
    route.teardown()
    dist.destroy_process_group()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs /dev/shm")
@pytest.mark.parametrize("params", [dict(direction="d2h", engine="ce", ring_mb=0.5, ring_slots=4),
                                    dict(direction="bidir", engine="ce", ring_mb=0.5, ring_slots=4),
                                    dict(direction="bidir", engine="ce", chunk_mb=0.125),
                                    dict(direction="h2d", engine="zc", ctas=8, ring_mb=0.5),
                                    dict(direction="bidir", engine="zc", ctas=8, ring_mb=0.5),
                                    dict(direction="bidir", engine="zc", ctas=8)])
def test_copy_route_variants_4proc_one_gpu(ext, tmp_path, params):
    mp.spawn(_copy_worker, args=(str(tmp_path / "init"), params, 1 << 20), nprocs=WORLD, join=True)
