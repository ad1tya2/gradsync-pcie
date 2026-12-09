"""Self-test: the pieces bench/routes.py relies on, checked before any timing job burns GPU time.

    torchrun --standalone --nproc_per_node=4 bench/selftest.py      (4 GPUs)
    pytest tests/test_routes_gpu.py                                  (single GPU, calls the check_* functions)

Single-GPU checks (any rank): add kernel fp32/fp16 incl. odd sizes and unaligned views; memcpy and zero-copy
kernel both directions on registered mapped host memory; device pointer == host pointer (UVA).
Multi-rank checks: shared /dev/shm buffer + interprocess events in a ring (rank r produces after a ~50 ms GPU sleep,
rank r+1 consumes): the consumer must see the new value, which proves the event wait orders the copies; a control run
without the wait should see the stale value (shows the test is sensitive). NCCL Options config fields exist.
Every failure raises (non-zero exit), so the sbatch stops before the long jobs.
"""
import mmap
import sys
import time

import torch
import torch.distributed as dist


def check_kernels(dev):
    """add_ against torch, fp32 and fp16, vector and scalar (unaligned) paths."""
    from bench.kernels import ext
    k = ext()
    g = torch.Generator(device=dev).manual_seed(0)
    for dtype, tol in ((torch.float32, 0.0), (torch.float16, 0.0)):  # same single rounding as torch: exact
        for n in (1, 7, 4096, 1_000_003):
            for off in (0, 1):  # off=1 makes the views 4 or 2 bytes off 16-byte alignment -> scalar path
                a = torch.randn(n + off, device=dev, generator=g).to(dtype)[off:]
                b = torch.randn(n + off, device=dev, generator=g).to(dtype)[off:]
                want = (a.float() + b.float()).to(dtype)
                k.add_(a, b)
                torch.cuda.synchronize()
                err = (a.float() - want.float()).abs().max().item() / max(want.float().abs().max().item(), 1e-30)
                if err > tol:
                    raise AssertionError(f"add_ {dtype} n={n} off={off}: rel err {err} > {tol}")
    return True


def check_registered_copies(dev, nbytes=(8 << 20) + 40, ctas=(1, 4, 16)):
    """memcpy_async and zc_copy, D2H and H2D, on an anonymous mmap registered Portable|Mapped (no dist needed).
    nbytes is deliberately not a multiple of 16 so the zero-copy tail path runs too."""
    from bench import hostmem
    from bench.kernels import ext
    k = ext()
    size = -(-nbytes // mmap.PAGESIZE) * mmap.PAGESIZE
    mm = mmap.mmap(-1, size)
    host = torch.frombuffer(mm, dtype=torch.uint8)
    ptr = host.data_ptr()
    dev_ptr = hostmem.host_register(ptr, size, "selftest anon mmap")
    try:
        src = torch.randint(0, 256, (nbytes,), dtype=torch.uint8, device=dev)
        dst = torch.empty_like(src)
        results = {"dev_ptr_equals_host_ptr": dev_ptr == ptr}
        engines = [("memcpy", None)] + [("zc", c) for c in ctas]
        for name, c in engines:
            host.zero_()
            dst.zero_()
            if c is None:
                k.memcpy_async(dev_ptr, src.data_ptr(), nbytes)
            else:
                k.zc_copy(dev_ptr, src.data_ptr(), nbytes, c, 512, 0, 0)
            torch.cuda.synchronize()
            if not torch.equal(host[:nbytes], src.cpu()):
                raise AssertionError(f"D2H {name} ctas={c}: host bytes differ from device")
            host[:nbytes].copy_(torch.randint(0, 256, (nbytes,), dtype=torch.uint8))
            if c is None:
                k.memcpy_async(dst.data_ptr(), dev_ptr, nbytes)
            else:
                k.zc_copy(dst.data_ptr(), dev_ptr, nbytes, c, 512, 0, 0)
            torch.cuda.synchronize()
            if not torch.equal(dst.cpu(), host[:nbytes]):
                raise AssertionError(f"H2D {name} ctas={c}: device bytes differ from host")
        return results
    finally:
        hostmem.host_unregister(ptr)
        del host
        try:
            mm.close()
        except BufferError:
            pass


def check_ring_copies(dev, nbytes=(4 << 20) + 4096, wrap=1 << 19, chunk=1 << 17, ctas=8):
    """Reused-ring copies on registered memory: memcpy_ring both directions and zc_copy with address wrapping,
    checked against routes.ring_chunks (which documents where every piece must land)."""
    from bench import hostmem
    from bench.kernels import ext
    from bench.routes import ring_chunks
    k = ext()
    mm = mmap.mmap(-1, wrap)
    host = torch.frombuffer(mm, dtype=torch.uint8)
    ptr = host.data_ptr()
    dev_ptr = hostmem.host_register(ptr, wrap, "selftest ring")
    try:
        src = torch.randint(0, 256, (nbytes,), dtype=torch.uint8, device=dev)
        src_c = src.cpu()
        want = torch.zeros(wrap, dtype=torch.uint8)
        for d, h, ln in ring_chunks(nbytes, chunk, wrap):
            want[h:h + ln] = src_c[d:d + ln]
        host.zero_()
        k.memcpy_ring(dev_ptr, src.data_ptr(), nbytes, chunk, wrap, 0)  # D2H through the ring
        torch.cuda.synchronize()
        if not torch.equal(host, want):
            raise AssertionError("memcpy_ring D2H: ring contents differ from ring_chunks")
        host.copy_(torch.randint(0, 256, (wrap,), dtype=torch.uint8))
        tiled = host.repeat(-(-nbytes // wrap))[:nbytes]
        for name, f in (("memcpy_ring", lambda dst: k.memcpy_ring(dst, dev_ptr, nbytes, chunk, 0, wrap)),
                        ("zc_copy", lambda dst: k.zc_copy(dst, dev_ptr, nbytes, ctas, 512, 0, wrap))):
            dst = torch.zeros(nbytes, dtype=torch.uint8, device=dev)
            f(dst.data_ptr())
            torch.cuda.synchronize()
            if not torch.equal(dst.cpu(), tiled):
                raise AssertionError(f"{name} H2D from ring: device bytes are not the tiled ring")
        k.zc_copy(dev_ptr, src.data_ptr(), nbytes, ctas, 512, wrap, 0)  # racy by design; must just stay in bounds
        torch.cuda.synchronize()
        return True
    finally:
        hostmem.host_unregister(ptr)
        del host
        try:
            mm.close()
        except BufferError:
            pass


def check_ring_handoff(ctx, nbytes=4 << 20, trials=3, sleep_cycles=100_000_000):
    """Rank r writes value (trial, r) into its shm region after a GPU sleep; rank r+1 reads it after waiting on
    r's interprocess event. Returns {'ok': True, 'control_saw_stale': bool}."""
    from bench import hostmem
    from bench.kernels import ext
    k = ext()
    r, w = ctx.rank, ctx.world
    prev = (r - 1) % w
    buf = hostmem.SharedHostBuffer("selftest_ring", nbytes, r, w, ctx.gloo, numa=ctx.numa)
    xev = hostmem.CrossRankEvents("selftest_ev", 1, r, w, ctx.gloo, ctx.dev)
    s_prod, s_cons = torch.cuda.Stream(), torch.cuda.Stream()
    n = nbytes // 4
    out = torch.empty(n, dtype=torch.float32, device=ctx.dev)
    stale_seen = None
    try:
        for seq in range(1, trials + 2):
            control = seq == trials + 1  # last round: consumer skips the event wait
            val = torch.full((n,), float(seq * 10 + r), device=ctx.dev)
            torch.cuda.synchronize()
            ctx.barrier()
            with torch.cuda.stream(s_prod):
                torch.cuda._sleep(sleep_cycles)  # ~50 ms: the consumer would overtake without the wait
                k.memcpy_async(buf.region_ptr(r), val.data_ptr(), nbytes)
                xev.record(0, s_prod, seq)
            with torch.cuda.stream(s_cons):
                if control:
                    xev.flags.wait(prev, 0, seq)  # host order only, no GPU-side wait
                else:
                    xev.wait(prev, 0, s_cons, seq)
                k.memcpy_async(out.data_ptr(), buf.region_ptr(prev), nbytes)
            torch.cuda.synchronize()
            got = out.unique().tolist()
            want = float(seq * 10 + prev)
            if control:
                stale_seen = got != [want]
            elif got != [want]:
                raise AssertionError(f"rank {r}: read {got[:4]} from rank {prev}, want {want}: event wait did not order")
        ctx.barrier()
        return {"ok": True, "control_saw_stale": stale_seen, "buffer": buf.info()}
    finally:
        torch.cuda.synchronize()
        ctx.barrier()
        xev.close()
        buf.close()


def check_nccl_options():
    opts = dist.ProcessGroupNCCL.Options()
    have = {f: hasattr(opts.config, f) for f in ("max_ctas", "min_ctas", "cta_policy")}
    if not (have["max_ctas"] and have["min_ctas"]):
        raise AssertionError(f"ProcessGroupNCCL.Options().config lacks fields: {have}")
    return have


def main():
    import argparse
    from bench import routes as R
    args = R.add_common_args(argparse.ArgumentParser()).parse_args(sys.argv[1:] or ["--out", "/tmp"])
    t0 = time.time()
    ctx = R.init(args)
    say = (lambda m: print(f"[selftest] {m}", flush=True)) if ctx.rank == 0 else (lambda m: None)
    say(f"init + extension {time.time() - t0:.1f}s; numa {ctx.gather(ctx.numa_info)}")
    ctx.gather(check_kernels(ctx.dev))
    say("add kernel fp32/fp16 ok on all ranks")
    res = ctx.gather(check_registered_copies(ctx.dev))
    say(f"registered memcpy + zero-copy D2H/H2D ok; dev_ptr==host_ptr per rank {[x['dev_ptr_equals_host_ptr'] for x in res]}")
    ctx.gather(check_ring_copies(ctx.dev))
    say("reused-ring memcpy + zero-copy (address wrap) ok")
    say(f"NCCL Options config fields {check_nccl_options()}")
    ring = ctx.gather(check_ring_handoff(ctx))
    say(f"ring handoff via shm + interprocess events ok; control (no wait) saw stale data: "
        f"{[x['control_saw_stale'] for x in ring]}; shm numa pages {[x['buffer']['numa_pages_after_first_touch'] for x in ring]}")
    if not all(x["control_saw_stale"] for x in ring):
        say("WARNING: control run without the event wait still read fresh data; the ordering test is weak here")
    ctx.barrier()
    dist.destroy_process_group()
    say(f"PASS in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
