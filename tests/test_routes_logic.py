"""CPU-only tests of the route logic (no GPU): slice/chunk partitioning, ce_staged issue order, and the cpu_reduce
host path over real /dev/shm shared buffers with 4 gloo processes (bench/hostmem.py without cudaHostRegister)."""
import os
import sys

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from bench import hostmem
from bench.routes import chunks, cpu_reduce_host, d2h_order, rel_err, ring_chunks, slices

WORLD = 4


@pytest.mark.parametrize("n", [0, 1, 7, 255, 256, 1023, 1024, 4097, 1_000_003, 26_214_400])
@pytest.mark.parametrize("align", [1, 64, 128])
def test_slices_cover_and_align(n, align):
    s = slices(n, WORLD, align)
    assert len(s) == WORLD
    assert s[0][0] == 0 and s[-1][1] == n
    for (a, b), (c, _) in zip(s, s[1:]):
        assert b == c and a <= b  # contiguous, ordered, disjoint
    for a, _ in s:
        assert a % align == 0 or a == n  # every start aligned (empty trailing slices sit at n)
    sizes = [b - a for a, b in s]
    assert max(sizes) - min(sizes) <= max(align, 1) * WORLD  # near-balanced


@pytest.mark.parametrize("lo,hi,chunk,align", [(0, 1000, 256, 64), (256, 1_000_003, 1 << 18, 64), (5, 5, 64, 64),
                                               (0, 100, 1, 64), (128, 129, 1 << 20, 64)])
def test_chunks(lo, hi, chunk, align):
    c = chunks(lo, hi, chunk, align)
    assert sum(b - a for a, b in c) == hi - lo
    assert all(a < b for a, b in c)
    assert all(a % align == lo % align for a, _ in c)  # alignment relative to the slice start is preserved
    assert all(b2 == a1 for (_, b2), (a1, _) in zip(c, c[1:]))


@pytest.mark.parametrize("rank", range(WORLD))
@pytest.mark.parametrize("nchunks", [[3, 3, 3, 3], [4, 4, 4, 1], [1, 1, 0, 0], [0, 0, 0, 0]])
def test_d2h_order(rank, nchunks):
    o = d2h_order(rank, WORLD, nchunks)
    want = {(j, c) for j in range(WORLD) for c in range(nchunks[j])}
    assert len(o) == len(want) and set(o) == want            # every piece exactly once
    assert [c for _, c in o] == sorted(c for _, c in o)       # chunk-major
    for c in range(max(nchunks)):
        js = [j for j, cc in o if cc == c]
        if rank in js:
            assert js[-1] == rank                             # own slice last within each chunk round
        if js:
            assert js[0] == next(((rank + i) % WORLD for i in range(1, WORLD + 1) if (rank + i) % WORLD in js))


@pytest.mark.parametrize("nbytes,chunk,wrap", [(64 << 20, 128 << 10, 512 << 10), (64 << 20, 8 << 20, 32 << 20),
                                               (1000, 64, 0), (1000, 64, 256), (100, 256, 512)])
def test_ring_chunks(nbytes, chunk, wrap):
    pieces = ring_chunks(nbytes, chunk, wrap)
    assert sum(ln for _, _, ln in pieces) == nbytes                       # every byte once, in order
    assert [d for d, _, _ in pieces] == list(range(0, nbytes, chunk))
    for d, h, ln in pieces:
        assert 0 < ln <= chunk
        if wrap:
            assert h + ln <= wrap and h == d % wrap                     # never straddles the ring end
        else:
            assert h == d
    if wrap and nbytes >= wrap:  # every slot reused round-robin
        slots = wrap // chunk
        assert [h // chunk for _, h, _ in pieces[:2 * slots]] == list(range(slots)) * 2 or len(pieces) < 2 * slots


def test_ring_chunks_rejects_misaligned_ring():
    with pytest.raises(AssertionError):
        ring_chunks(1000, 96, 256)


def test_split_share_keeps_hyperthreads_together():
    cpus = {0, 1, 2, 3, 20, 21, 22, 23}  # 4 cores + their siblings on one socket
    core = lambda c: c % 20  # noqa: E731 - sibling of cpu c is c +- 20, as on the target nodes
    a, b = hostmem.split_share(cpus, 2, 0, core), hostmem.split_share(cpus, 2, 1, core)
    assert a | b == cpus and not a & b
    assert {core(c) for c in a}.isdisjoint({core(c) for c in b}) and len(a) == len(b) == 4
    assert hostmem.split_share({0, 1, 2}, 2, 1, lambda c: c) == {2}  # no sibling info: plain sorted split


def test_rel_err():
    a = torch.randn(1000)
    assert rel_err(a, a) == 0.0
    assert abs(rel_err(a * (1 + 1e-3), a) - 1e-3) < 1e-6  # the scaled copy is itself rounded to fp32


# ---------------------------------------------------------------- 4 CPU processes, shared /dev/shm buffers

def _init(rank, init_file):
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=WORLD)
    return dist.new_group(backend="gloo")


def _cpu_reduce_worker(rank, init_file, n, dtype_name, numa):
    dtype = {"fp32": torch.float32, "fp16": torch.float16}[dtype_name]
    g = _init(rank, init_file)
    es = torch.finfo(dtype).bits // 8
    sl = slices(n, WORLD, 256 // es)
    stage = hostmem.SharedHostBuffer("t_stage", n * es, rank, WORLD, g, numa=numa, register=False)
    result = hostmem.SharedHostBuffer("t_result", max(b - a for a, b in sl) * es, rank, WORLD, g, numa=numa,
                                      register=False)
    flags = hostmem.Flags("t_flags", 2, rank, WORLD, g)
    stage2d = stage.bytes.view(dtype).as_strided((WORLD, n), (stage.region_bytes // es, 1))
    gen = torch.Generator().manual_seed(rank)
    for seq in (1, 2):  # two iterations: the second must not be satisfied by the first one's flags
        x = (torch.randn(n, generator=gen) * seq).to(dtype)
        stage.region(rank, dtype, n).copy_(x)
        flags.post(0, seq)
        for p in range(WORLD):
            flags.wait(p, 0, seq, timeout=30)
        lo, hi = sl[rank]
        cpu_reduce_host(stage2d, result.region(rank, dtype, hi - lo), lo, hi)
        flags.post(1, seq)
        for p in range(WORLD):
            flags.wait(p, 1, seq, timeout=30)
        out = torch.cat([result.region(j, dtype, b - a) for j, (a, b) in enumerate(sl)])
        ref = x.float().clone()
        dist.all_reduce(ref, group=g)
        tol = 1e-6 if dtype == torch.float32 else 1e-3
        err = rel_err(out, ref)
        assert out.numel() == n and err <= tol, f"rank {rank} seq {seq}: err {err}"
        dist.barrier(group=g)
    if rank == 0:
        with pytest.raises(TimeoutError):
            flags.wait(1, 0, 99, timeout=0.2)  # never posted: must raise, not hang
    dist.barrier(group=g)
    # the /dev/shm names were unlinked right after mapping: nothing left behind
    assert not [f for f in os.listdir("/dev/shm") if stage.name in f or result.name in f]
    flags.close()
    stage.close()
    result.close()
    dist.destroy_process_group()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs /dev/shm")
@pytest.mark.parametrize("n,dtype_name,numa", [(1_000_003, "fp32", "local"), (262_144, "fp16", "default"),
                                               (5, "fp32", "local")])
def test_cpu_reduce_shm_4proc(tmp_path, n, dtype_name, numa):
    mp.spawn(_cpu_reduce_worker, args=(str(tmp_path / "init"), n, dtype_name, numa), nprocs=WORLD, join=True)


def test_registry_flags():
    """allgather_nccl is opt-in and never matches the all-reduce 'nccl_*' patterns; pipelined routes from the flags."""
    import argparse
    from bench.routes import add_common_args, build_registry, select
    p = add_common_args(argparse.ArgumentParser())
    reg = build_registry(p.parse_args(["--out", "x"]), 68, 16)
    assert "allgather_nccl" not in reg and "cpu_reduce_pipe_t16_ch2" in reg and "cpu_reduce_t32" not in reg
    reg = build_registry(p.parse_args(["--out", "x", "--allgather", "--pipe-chunk-mb", "4"]), 68, 16)
    assert "allgather_nccl" in reg and "allgather_nccl" not in select(reg, "nccl_*")
    assert select(reg, "nccl_default,ce_staged_ch4,cpu_reduce_t16,cpu_reduce_pipe_t16_ch4") == \
        ["nccl_default", "ce_staged_ch4", "cpu_reduce_t16", "cpu_reduce_pipe_t16_ch4"]
