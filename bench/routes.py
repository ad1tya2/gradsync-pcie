"""Time per route vs message size for a 4-GPU "all-reduce" (or the copy it is built from).

One process per GPU, exactly like DDP:
    torchrun --standalone --nproc_per_node=4 bench/routes.py --out DIR [--routes 'nccl_*,ce_staged*'] [--dtype fp16]

Routes (REGISTRY, built from flags by build_registry; a new route or machine is a new entry, not new code):
  link_{d2h,h2d,bidir}_{alone,conc}       cudaMemcpyAsync on registered /dev/shm memory; one GPU at a time or all 4
  nccl_default, nccl_ctas{N}, nccl_minch{N} torch all_reduce; ProcessGroupNCCL.Options().config.max_ctas / min_ctas
  allgather_nccl (--allgather)             torch all_gather_into_tensor; size = per-rank part, output 4x
  ce_staged_ch{MB}                         copy-engine host-staged reduce-scatter + all-gather, chunked/pipelined
  cpu_reduce_t{T}                          D2H to shm, rank r sums slice r on the host (T threads total), H2D
  zerocopy_{write,read}_ctas{N}_{mode}     SM-driven copy into/out of mapped host memory, same buffer as link_*

Timing protocol: per repetition, torch.cuda.synchronize + gloo barrier, then CUDA events around
route.run() on each rank; per-rank times are gathered over gloo (outside the timed region); the repetition's time is
the max over ranks (a collective is done when its slowest rank is). Warmup discarded; median/min/max over reps.
Numerics: before timing each size, every reduction route's output is compared with NCCL all_reduce of the same
input (normwise relative error ||out-ref||/||ref|| <= 1e-6 fp32, 1e-3 fp16); copies must be bit-exact. Failing
raises on every rank.

Output: DIR/routes_<tag>.json (env.meta.collect_meta() embedded, rewritten after every route so a timeout keeps
what finished) and DIR/summary_<tag>.md.
"""
import argparse
import fnmatch
import json
import os
import statistics
import sys
import time

import torch
import torch.distributed as dist

from bench import hostmem

MB = 1 << 20
ALIGN_BYTES = 256  # slice/chunk boundaries: keeps 16-byte vector paths aligned in kernels and memcpys
DTYPES = {"fp32": torch.float32, "fp16": torch.float16}
TOL = {"fp32": 1e-6, "fp16": 1e-3}


# ======================================================================== pure logic (unit-tested on CPU)

def ceil_div(a, b):
    return -(-a // b)


def slices(n, world, align):
    """Split n elements into `world` contiguous slices with boundaries on multiples of `align` elements.
    Trailing slices may be shorter or empty when n is small. Returns [(lo, hi)] * world covering [0, n)."""
    q = ceil_div(ceil_div(n, world), align) * align
    return [(min(i * q, n), min((i + 1) * q, n)) for i in range(world)]


def chunks(lo, hi, chunk, align):
    """Split [lo, hi) into pieces of `chunk` elements (rounded up to `align`); the last piece takes the rest."""
    chunk = max(align, ceil_div(chunk, align) * align)
    return [(a, min(a + chunk, hi)) for a in range(lo, hi, chunk)]


def d2h_order(rank, world, nchunks):
    """Issue order of rank's D2H pieces in ce_staged: chunk-major so every consumer gets its first chunk early,
    peers rotated from rank+1 and the own slice last (only needed locally). Returns [(slice j, chunk c)]."""
    order = []
    for c in range(max(nchunks) if nchunks else 0):
        for i in range(1, world + 1):
            j = (rank + i) % world
            if c < nchunks[j]:
                order.append((j, c))
    return order


def ring_chunks(nbytes, chunk, wrap):
    """Pieces of a copy through a reused host ring: [(device offset, host offset, length)], issue order.
    wrap = ring size in bytes (0: unique buffer), a multiple of chunk. Mirrors memcpy_ring in bench/kernels.py."""
    assert chunk > 0 and (wrap == 0 or wrap % chunk == 0), (chunk, wrap)
    return [(o, o % wrap if wrap else o, min(chunk, nbytes - o)) for o in range(0, nbytes, chunk)]


def cpu_reduce_host(stage2d, out, lo, hi):
    """out[:] = sum over ranks of stage2d[:, lo:hi] (one pass, torch intra-op threads; fp16 accumulates in fp32)."""
    torch.sum(stage2d[:, lo:hi], dim=0, out=out)


def rel_err(a, ref):
    """Normwise relative error in fp64: robust to summation-order rounding, unlike a per-element test."""
    a, ref = a.double(), ref.double()
    return (torch.linalg.vector_norm(a - ref) / torch.linalg.vector_norm(ref).clamp_min(1e-30)).item()


def stats(xs):
    return {"median_ms": statistics.median(xs), "min_ms": min(xs), "max_ms": max(xs)}


def parse_list(s, typ=float):
    return [typ(v) for v in str(s).split(",") if v.strip()]


# ======================================================================== runtime context

class Ctx:
    def __init__(self, args):
        self.args = args
        self.rank, self.world = dist.get_rank(), dist.get_world_size()
        self.dev = torch.device("cuda", torch.cuda.current_device())
        self.gloo = dist.new_group(backend="gloo")  # control plane: barriers, handle exchange, result gathering
        self.main = torch.cuda.Stream()             # every route is timed on this stream
        self.numa = args.numa
        self.numa_info = {}  # filled by init() (numa_bind or the 'default' description)
        self.sm_count = torch.cuda.get_device_properties(self.dev).multi_processor_count

    def barrier(self):
        dist.barrier(group=self.gloo)

    def gather(self, obj):
        out = [None] * self.world
        dist.all_gather_object(out, obj, group=self.gloo)
        return out

    def host_buffer(self, tag, region_bytes):
        return hostmem.SharedHostBuffer(tag, region_bytes, self.rank, self.world, self.gloo, numa=self.numa)


def _ev(timing=True):
    return torch.cuda.Event(enable_timing=timing)


# ======================================================================== routes

class Route:
    """Lifecycle (all collective, same order on every rank): __init__ -> [setup(n, dtype) -> reset/run... ->
    teardown()] per size -> close(). run() enqueues on the current stream (ctx.main) and may block on the host."""
    kind = "allreduce"   # 'allreduce' (output checked against NCCL) | 'copy' | 'allgather' (bit-exact check())
    mode = "conc"        # 'conc': all ranks run together; 'alone': one rank at a time, the others idle

    def __init__(self, ctx, **params):
        self.ctx, self.params = ctx, params

    def setup(self, n, dtype):
        self.n, self.dtype, self.es = n, dtype, torch.finfo(dtype).bits // 8
        self.buf = torch.empty(n, dtype=dtype, device=self.ctx.dev)

    def reset(self, x):
        self.buf.copy_(x)  # in-place all-reduce grows values x4 per run; restart from the pristine input

    def run(self):
        raise NotImplementedError

    def output(self):
        return self.buf

    def phases(self):
        return None

    def teardown(self):
        self.buf = None

    def close(self):
        pass


class NcclRoute(Route):
    """torch.distributed.all_reduce, default group or one built with ProcessGroupNCCL.Options().config knobs."""

    def __init__(self, ctx, max_ctas=None, min_ctas=None):
        super().__init__(ctx, max_ctas=max_ctas, min_ctas=min_ctas)
        self.pg = None
        if max_ctas or min_ctas:
            # NCCL rejects min_ctas alone ("min/max channels 2/-2147483648"): the unset max is a
            # sentinel, so pair min_ctas with an explicit max (32 = NCCL's default channel cap).
            if min_ctas and not max_ctas:
                max_ctas = max(32, int(min_ctas))
            opts = dist.ProcessGroupNCCL.Options()
            for k, v in (("max_ctas", max_ctas), ("min_ctas", min_ctas)):
                if v:
                    if not hasattr(opts.config, k):
                        raise RuntimeError(f"ProcessGroupNCCL.Options().config has no '{k}' in torch {torch.__version__}")
                    setattr(opts.config, k, int(v))
            self.pg = dist.new_group(backend="nccl", pg_options=opts)

    def run(self):
        dist.all_reduce(self.buf, group=self.pg)

    def close(self):
        if self.pg is not None:
            dist.destroy_process_group(self.pg)


class NcclAllGatherRoute(Route):
    """torch all_gather_into_tensor: each rank contributes its n-element buffer, every rank receives world * n.
    Size convention: the --sizes value is the per-rank contribution S (output 4S); algbw = 4S / time and
    busbw = algbw * (w-1)/w (nccl-tests). Checked bit-exact against the inputs gathered over gloo.
    Tail-split feasibility: all-gather of the embedding output-grads instead of all-reducing the dense wte grad."""
    kind = "allgather"

    def setup(self, n, dtype):
        super().setup(n, dtype)
        self.out = torch.empty(n * self.ctx.world, dtype=dtype, device=self.ctx.dev)

    def run(self):
        dist.all_gather_into_tensor(self.out, self.buf)

    def output(self):
        return self.out

    def check(self):
        torch.cuda.synchronize()
        mine = self.buf.cpu()
        parts = [torch.empty_like(mine) for _ in range(self.ctx.world)]
        dist.all_gather(parts, mine, group=self.ctx.gloo)
        return 0.0 if torch.equal(self.out.cpu(), torch.cat(parts)) else float("inf")

    def teardown(self):
        self.out = None
        super().teardown()


class CopyRoute(Route):
    """One rank's data over its own PCIe link to/from its region of a registered shared host buffer.
    engine 'ce' = cudaMemcpyAsync (copy engine), 'zc' = zero-copy kernel with `ctas` CTAs (SMs).

    Host footprint (the DDIO/LLC hypothesis):
      default            one unique host buffer as large as the message
      ring_mb=R          the message cycles through a reused host ring of R MB (power of two); ce copies it in
                         R/ring_slots pieces (ring_chunks), zc wraps addresses in one launch
      chunk_mb=C         unique buffer, ce copies in C MB pieces: the control that separates per-copy overhead
                         from the footprint effect
    Rings are only applied when smaller than the message (otherwise the route is the plain one)."""
    kind = "copy"

    def __init__(self, ctx, direction, mode, engine="ce", ctas=None, threads=512, ring_mb=None, ring_slots=4,
                 chunk_mb=None):
        super().__init__(ctx, direction=direction, mode=mode, engine=engine, ctas=ctas, threads=threads,
                         ring_mb=ring_mb, ring_slots=ring_slots, chunk_mb=chunk_mb)
        self.direction, self.mode, self.engine, self.ctas, self.threads = direction, mode, engine, ctas, threads
        self.ring_mb, self.ring_slots, self.chunk_mb = ring_mb, ring_slots, chunk_mb

    def setup(self, n, dtype):
        super().setup(n, dtype)
        from bench.kernels import ext
        self.k = ext()
        self.nb = n * self.es
        ring = int(self.ring_mb * MB) if self.ring_mb else 0
        self.wrap = ring if 0 < ring < self.nb else 0           # host ring size in bytes (0: unique buffer)
        if self.wrap and self.nb % 16:
            raise ValueError(f"ring routes need a message size that is a multiple of 16 B (got {self.nb})")
        if self.wrap:
            self.chunk = self.wrap // self.ring_slots
        elif self.chunk_mb:
            self.chunk = int(self.chunk_mb * MB)
        else:
            self.chunk = 0                                     # one copy
        foot = self.wrap or self.nb
        self.half = ceil_div(foot, 4096) * 4096
        self.host = self.ctx.host_buffer("copy", 2 * self.half)  # [d2h target | h2d source] per rank
        self.dst_dev = torch.empty_like(self.buf)
        g = torch.Generator().manual_seed(1000 + self.ctx.rank)
        self.h2d_src = self.host.region(self.ctx.rank)[self.half:self.half + foot]
        self.h2d_src.copy_(torch.randint(0, 256, (foot,), dtype=torch.uint8, generator=g))
        self.s2 = torch.cuda.Stream()

    def _copy(self, dst, src, dst_wrap, src_wrap):
        if self.engine == "zc":
            self.k.zc_copy(dst, src, self.nb, self.ctas, self.threads, dst_wrap, src_wrap)
        elif self.chunk:
            self.k.memcpy_ring(dst, src, self.nb, self.chunk, dst_wrap, src_wrap)
        else:
            self.k.memcpy_async(dst, src, self.nb)

    def run(self):
        r = self.ctx.rank
        d2h = (self.host.region_ptr(r), self.buf.data_ptr(), self.wrap, 0)
        h2d = (self.dst_dev.data_ptr(), self.host.region_ptr(r, self.half), 0, self.wrap)
        if self.direction == "d2h":
            self._copy(*d2h)
        elif self.direction == "h2d":
            self._copy(*h2d)
        else:  # bidir: both directions at once on two streams
            main = torch.cuda.current_stream()
            self.s2.wait_stream(main)
            self._copy(*d2h)
            with torch.cuda.stream(self.s2):
                self._copy(*h2d)
            main.wait_stream(self.s2)

    def check(self):
        """Bit-exact copy check of the bytes this route moves (ring: the bytes the ring must end up holding)."""
        torch.cuda.synchronize()
        ok = True
        src = self.buf.view(torch.uint8).cpu()
        if self.direction in ("d2h", "bidir"):
            got = self.host.region(self.ctx.rank)[:self.wrap or self.nb]
            if not self.wrap:
                ok &= torch.equal(got, src)
            elif self.engine == "ce":  # pieces land in issue order, so each ring slot holds the last piece mapped to it
                want = torch.empty_like(got)
                for dev_off, host_off, ln in ring_chunks(self.nb, self.chunk, self.wrap):
                    want[host_off:host_off + ln] = src[dev_off:dev_off + ln]
                ok &= torch.equal(got, want)
            # zc d2h into a ring: threads race on the same ring bytes, so the final contents are not defined
        if self.direction in ("h2d", "bidir"):
            got = self.dst_dev.view(torch.uint8).cpu()
            want = self.h2d_src.repeat(ceil_div(self.nb, self.h2d_src.numel()))[:self.nb]
            ok &= torch.equal(got, want)
        return 0.0 if ok else float("inf")

    def bytes_moved(self):
        return self.nb * (2 if self.direction == "bidir" else 1)

    def teardown(self):
        torch.cuda.synchronize()
        self.h2d_src = self.dst_dev = None
        self.host.close()
        super().teardown()


class CeStagedRoute(Route):
    """Copy-engine host-staged reduce-scatter + all-gather, pipelined in chunks of `chunk_mb`.

    Rank r: (1) D2H its whole bucket into its stage region, chunk-major (d2h_order);
            (2) for each chunk c of its own slice r: H2D the 3 peers' copies of that chunk into device scratch,
                add them into its bucket in place, D2H the reduced chunk into result region r;
            (3) H2D every other rank's reduced slice from the result regions into its bucket.
    Streams: d2h, h2d, comp (add kernel). Cross-rank order: CrossRankEvents (see bench/hostmem.py).
    Same-process hazards: the in-place add of chunk (r,c) and the gather H2D into chunk (j,c) both wait for this
    rank's own D2H of that chunk. Device scratch is 3 full slices (no slot reuse, so no WAR hazards)."""

    def __init__(self, ctx, chunk_mb=4.0):
        super().__init__(ctx, chunk_mb=chunk_mb)
        self.chunk_mb = chunk_mb
        self.seq = 0

    def setup(self, n, dtype):
        super().setup(n, dtype)
        from bench.kernels import ext
        c, w, r = self.ctx, self.ctx.world, self.ctx.rank
        self.k = ext()
        align = ALIGN_BYTES // self.es
        self.sl = slices(n, w, align)
        self.ch = [chunks(lo, hi, int(self.chunk_mb * MB) // self.es, align) for lo, hi in self.sl]
        self.K = K = max(1, max(len(x) for x in self.ch))
        slice_max = max(hi - lo for lo, hi in self.sl)
        self.stage = c.host_buffer("ce_stage", n * self.es)              # region j = rank j's whole bucket
        self.result = c.host_buffer("ce_result", max(1, slice_max) * self.es)  # region j = reduced slice j
        # event k = j*K + c: "my D2H of chunk c of slice j is done";  w*K + c: "my reduced chunk c is in shm"
        self.xev = hostmem.CrossRankEvents("ce_ev", w * K + K, r, w, c.gloo, c.dev)
        lo_r, hi_r = self.sl[r]
        self.peers = [(r + i) % w for i in range(1, w)]
        self.scratch = {p: torch.empty(hi_r - lo_r, dtype=dtype, device=c.dev) for p in self.peers}
        self.h2d_done = {p: [_ev(False) for _ in range(K)] for p in self.peers}
        self.add_done = [_ev(False) for _ in range(K)]
        self.s_d2h, self.s_h2d, self.s_comp = torch.cuda.Stream(), torch.cuda.Stream(), torch.cuda.Stream()

    def run(self):
        self.seq += 1
        seq, r, w, K, es = self.seq, self.ctx.rank, self.ctx.world, self.K, self.es
        k, xev, buf = self.k, self.xev, self.buf
        main = torch.cuda.current_stream()
        for s in (self.s_d2h, self.s_h2d, self.s_comp):
            s.wait_stream(main)
        # (1) whole bucket -> my stage region
        with torch.cuda.stream(self.s_d2h):
            for j, c in d2h_order(r, w, [len(x) for x in self.ch]):
                a, b = self.ch[j][c]
                k.memcpy_async(self.stage.region_ptr(r, a * es), buf.data_ptr() + a * es, (b - a) * es)
                xev.record(j * K + c, self.s_d2h, seq)
        # (2) reduce my slice, chunk by chunk
        lo_r = self.sl[r][0]
        for c, (a, b) in enumerate(self.ch[r]):
            with torch.cuda.stream(self.s_h2d):
                for p in self.peers:
                    xev.wait(p, r * K + c, self.s_h2d, seq)
                    k.memcpy_async(self.scratch[p].data_ptr() + (a - lo_r) * es, self.stage.region_ptr(p, a * es),
                                   (b - a) * es)
                    self.h2d_done[p][c].record(self.s_h2d)
            with torch.cuda.stream(self.s_comp):
                self.s_comp.wait_event(xev.own[r * K + c])  # my own D2H of this chunk has read it
                for p in self.peers:
                    self.s_comp.wait_event(self.h2d_done[p][c])
                    k.add_(buf[a:b], self.scratch[p][a - lo_r:b - lo_r])
                self.add_done[c].record(self.s_comp)
            with torch.cuda.stream(self.s_d2h):
                self.s_d2h.wait_event(self.add_done[c])
                k.memcpy_async(self.result.region_ptr(r, (a - lo_r) * es), buf.data_ptr() + a * es, (b - a) * es)
                xev.record(w * K + c, self.s_d2h, seq)
        # (3) all-gather the other slices
        with torch.cuda.stream(self.s_h2d):
            for c in range(K):
                for j in self.peers:
                    if c >= len(self.ch[j]):
                        continue
                    a, b = self.ch[j][c]
                    xev.wait(j, w * K + c, self.s_h2d, seq)
                    self.s_h2d.wait_event(xev.own[j * K + c])  # my D2H of this chunk is done before overwriting it
                    k.memcpy_async(buf.data_ptr() + a * es, self.result.region_ptr(j, (a - self.sl[j][0]) * es),
                                   (b - a) * es)
        for s in (self.s_d2h, self.s_h2d, self.s_comp):
            main.wait_stream(s)

    def teardown(self):
        torch.cuda.synchronize()
        self.ctx.barrier()  # nobody may still be reading my shm regions
        self.xev.close()
        self.stage.close()
        self.result.close()
        self.scratch = None
        super().teardown()


class CpuReduceRoute(Route):
    """D2H the whole bucket to my stage region; rank r sums slice r of all stage regions on the host
    (torch, threads_total // world threads per rank) into result region r; then H2D every slice.
    Not pipelined: phases are reported separately (d2h, wait for peers, cpu_add, wait, h2d)."""

    def __init__(self, ctx, threads_total):
        super().__init__(ctx, threads_total=threads_total)
        self.threads = max(1, threads_total // ctx.world)
        self.seq = 0

    def setup(self, n, dtype):
        super().setup(n, dtype)
        from bench.kernels import ext
        c, w = self.ctx, self.ctx.world
        self.k = ext()
        self.sl = slices(n, w, ALIGN_BYTES // self.es)
        slice_max = max(hi - lo for lo, hi in self.sl)
        self.stage = c.host_buffer("cpu_stage", n * self.es)
        self.result = c.host_buffer("cpu_result", max(1, slice_max) * self.es)
        self.stage2d = self.stage.bytes.view(dtype).as_strided((w, n), (self.stage.region_bytes // self.es, 1))
        self.flags = hostmem.Flags("cpu_flags", 2, c.rank, w, c.gloo)  # 0: my D2H done, 1: my slice reduced
        self.s_d2h, self.s_h2d = torch.cuda.Stream(), torch.cuda.Stream()
        self.e = [_ev() for _ in range(4)]
        self._threads_before = torch.get_num_threads()
        torch.set_num_threads(self.threads)

    def run(self):
        self.seq += 1
        seq, r, w, es, e = self.seq, self.ctx.rank, self.ctx.world, self.es, self.e
        main = torch.cuda.current_stream()
        self.s_d2h.wait_stream(main)
        with torch.cuda.stream(self.s_d2h):
            e[0].record()
            self.k.memcpy_async(self.stage.region_ptr(r), self.buf.data_ptr(), self.n * es)
            e[1].record()
        e[1].synchronize()
        self.flags.post(0, seq)
        t0 = time.perf_counter()
        for p in range(w):
            self.flags.wait(p, 0, seq)
        t1 = time.perf_counter()
        lo, hi = self.sl[r]
        cpu_reduce_host(self.stage2d, self.result.region(r, self.dtype, hi - lo), lo, hi)
        t2 = time.perf_counter()
        self.flags.post(1, seq)
        for p in range(w):
            self.flags.wait(p, 1, seq)
        t3 = time.perf_counter()
        self.s_h2d.wait_stream(main)
        with torch.cuda.stream(self.s_h2d):
            e[2].record()
            for j, (a, b) in enumerate(self.sl):
                if b > a:
                    self.k.memcpy_async(self.buf.data_ptr() + a * es, self.result.region_ptr(j), (b - a) * es)
            e[3].record()
        main.wait_stream(self.s_h2d)
        self._host = (t1 - t0, t2 - t1, t3 - t2)

    def phases(self):
        self.e[3].synchronize()
        w1, add, w2 = (1e3 * x for x in self._host)
        return {"d2h_ms": self.e[0].elapsed_time(self.e[1]), "wait_peers_d2h_ms": w1, "cpu_add_ms": add,
                "wait_peers_add_ms": w2, "h2d_ms": self.e[2].elapsed_time(self.e[3])}

    def teardown(self):
        torch.cuda.synchronize()
        self.ctx.barrier()
        torch.set_num_threads(self._threads_before)
        self.stage2d = None
        self.flags.close()
        self.stage.close()
        self.result.close()
        super().teardown()


class CpuReducePipelinedRoute(Route):
    """cpu_reduce in chunks so D2H of chunk c+1, the host add of chunk c and the H2D of chunk c-1 overlap.
    Uses no SMs at all (copy engines + host CPUs), the candidate that survived the GEMM contention test.

    Rank r: D2H its bucket chunk-major (d2h_order) on one stream, one event per piece. One host thread does
    everything: its progress engine (_pump) posts flag[j*K+c] = seq for every finished D2H piece, in issue order, and
    runs inside every flag wait, so peers learn about pieces while this rank waits for theirs. For each chunk c of
    its slice: wait for all 4 ranks' piece (r, c), sum it on the host into result region r, post flag[w*K+c]; then,
    trailing one round, enqueue the H2D of every rank's reduced chunk c-1 as its flag appears. The H2D into chunk
    (j, c) waits on this rank's own D2H of that chunk (in-place hazard). Before returning, every remaining D2H flag
    is posted (else a peer could wait on it while this rank sits in the next barrier).
    A helper thread posting the D2H flags: it got the GIL from the spinning main thread only every
    5 ms switch interval, a ~25 ms floor at every size. Pieces are not posted while the host sum of a chunk runs."""

    def __init__(self, ctx, threads_total, chunk_mb=2.0):
        super().__init__(ctx, threads_total=threads_total, chunk_mb=chunk_mb)
        self.threads = max(1, threads_total // ctx.world)
        self.chunk_mb = chunk_mb
        self.seq = 0

    def setup(self, n, dtype):
        super().setup(n, dtype)
        from bench.kernels import ext
        c, w = self.ctx, self.ctx.world
        self.k = ext()
        align = ALIGN_BYTES // self.es
        self.sl = slices(n, w, align)
        self.ch = [chunks(lo, hi, int(self.chunk_mb * MB) // self.es, align) for lo, hi in self.sl]
        self.K = K = max(1, max(len(x) for x in self.ch))
        slice_max = max(hi - lo for lo, hi in self.sl)
        self.stage = c.host_buffer("cpup_stage", n * self.es)
        self.result = c.host_buffer("cpup_result", max(1, slice_max) * self.es)
        self.stage2d = self.stage.bytes.view(dtype).as_strided((w, n), (self.stage.region_bytes // self.es, 1))
        self.flags = hostmem.Flags("cpup_flags", w * K + K, c.rank, w, c.gloo)
        self.d2h_ev = {jc: torch.cuda.Event() for jc in d2h_order(c.rank, w, [len(x) for x in self.ch])}
        self.s_d2h, self.s_h2d = torch.cuda.Stream(), torch.cuda.Stream()
        self._pending, self._seq_posting = [], 0
        self._threads_before = torch.get_num_threads()
        torch.set_num_threads(self.threads)

    def _pump(self):
        """Post the D2H flag of every finished piece (pieces finish in issue order on s_d2h)."""
        p = self._pending
        while p and p[-1][1].query():
            (j, c), _ = p.pop()
            self.flags.post(j * self.K + c, self._seq_posting)

    def _drain(self):
        while self._pending:
            self._pending[-1][1].synchronize()
            self._pump()

    def _h2d(self, c, seq):
        """Enqueue the H2D of every rank's reduced chunk c (waiting for each rank's flag)."""
        es, K, w = self.es, self.K, self.ctx.world
        with torch.cuda.stream(self.s_h2d):
            for j in range(w):
                if c >= len(self.ch[j]):
                    continue
                a, b = self.ch[j][c]
                self.flags.wait(j, w * K + c, seq, spin=self._pump)
                self.s_h2d.wait_event(self.d2h_ev[(j, c)])
                self.k.memcpy_async(self.buf.data_ptr() + a * es, self.result.region_ptr(j, (a - self.sl[j][0]) * es),
                                    (b - a) * es)

    def run(self):
        self.seq += 1
        seq, r, w, K, es = self.seq, self.ctx.rank, self.ctx.world, self.K, self.es
        main = torch.cuda.current_stream()
        self.s_d2h.wait_stream(main)
        self.s_h2d.wait_stream(main)
        with torch.cuda.stream(self.s_d2h):
            for (j, c), ev in self.d2h_ev.items():  # dict order == issue order
                a, b = self.ch[j][c]
                self.k.memcpy_async(self.stage.region_ptr(r, a * es), self.buf.data_ptr() + a * es, (b - a) * es)
                ev.record()
        self._pending = list(self.d2h_ev.items())[::-1]  # stack: next piece to finish at the end
        self._seq_posting = seq
        lo_r = self.sl[r][0]
        add_s = wait_s = 0.0
        for c in range(K):
            if c < len(self.ch[r]):
                a, b = self.ch[r][c]
                t0 = time.perf_counter()
                for p in range(w):
                    self.flags.wait(p, r * K + c, seq, spin=self._pump)
                t1 = time.perf_counter()
                cpu_reduce_host(self.stage2d, self.result.region(r, self.dtype, self.sl[r][1] - lo_r)[a - lo_r:b - lo_r],
                                a, b)
                add_s += time.perf_counter() - t1
                wait_s += t1 - t0
                self.flags.post(w * K + c, seq)
                self._pump()
            if c > 0:
                self._h2d(c - 1, seq)
        self._h2d(K - 1, seq)
        self._drain()  # peers may still need my last pieces' flags
        main.wait_stream(self.s_h2d)
        self._host = (wait_s, add_s)

    def phases(self):
        return {"wait_peers_d2h_ms": 1e3 * self._host[0], "cpu_add_ms": 1e3 * self._host[1]}

    def teardown(self):
        torch.cuda.synchronize()
        self.ctx.barrier()
        torch.set_num_threads(self._threads_before)
        self.stage2d = None
        self.flags.close()
        self.stage.close()
        self.result.close()
        super().teardown()


def build_registry(a, sm_count, allowed_cpus):
    """name -> (class, params). Machine-specific values (SM count, CPUs) come from the running machine."""
    R = {}
    for d in ("d2h", "h2d", "bidir"):
        for mode in ("alone", "conc"):
            R[f"link_{d}_{mode}"] = (CopyRoute, dict(direction=d, mode=mode, engine="ce"))
    R["nccl_default"] = (NcclRoute, {})
    if a.allgather:  # opt-in: its output is world x the size, and it is not an all-reduce
        R["allgather_nccl"] = (NcclAllGatherRoute, {})
    for c in parse_list(a.nccl_ctas, int):
        R[f"nccl_ctas{c}"] = (NcclRoute, dict(max_ctas=c))
    for c in parse_list(a.nccl_minch, int):
        R[f"nccl_minch{c}"] = (NcclRoute, dict(min_ctas=c))
    for mb in parse_list(a.chunk_mb):
        R[f"ce_staged_ch{mb:g}"] = (CeStagedRoute, dict(chunk_mb=mb))
    for t in parse_list(a.cpu_threads, int):
        if t <= allowed_cpus:
            R[f"cpu_reduce_t{t}"] = (CpuReduceRoute, dict(threads_total=t))
    zc = [sm_count if v == "sm" else int(v) for v in a.zc_ctas.split(",") if v.strip()]
    for c in zc:
        for name, d in (("write", "d2h"), ("read", "h2d")):
            for mode in ("alone", "conc"):
                R[f"zerocopy_{name}_ctas{c}_{mode}"] = (CopyRoute, dict(direction=d, mode=mode, engine="zc", ctas=c))
        # kernel read + kernel write at once (two kernels on two streams, c CTAs each)
        R[f"zerocopy_bidir_ctas{c}_conc"] = (CopyRoute, dict(direction="bidir", mode="conc", engine="zc", ctas=c))
    for t in parse_list(a.cpu_threads, int):
        for mb in parse_list(a.pipe_chunk_mb):
            if t <= allowed_cpus:
                R[f"cpu_reduce_pipe_t{t}_ch{mb:g}"] = (CpuReducePipelinedRoute, dict(threads_total=t, chunk_mb=mb))
    # reused staging ring per GPU (follow-up, off unless --ring-mb is given), plus unique-buffer chunked controls
    ring_zc = [sm_count if v == "sm" else int(v) for v in a.ring_zc_ctas.split(",") if v.strip()]
    for rmb in parse_list(a.ring_mb):
        ch = rmb / a.ring_slots
        for d in ("d2h", "h2d", "bidir"):
            R[f"link_{d}_conc_ring{rmb:g}"] = (CopyRoute, dict(direction=d, mode="conc", engine="ce", ring_mb=rmb,
                                                                ring_slots=a.ring_slots))
            R[f"link_{d}_conc_ch{ch:g}"] = (CopyRoute, dict(direction=d, mode="conc", engine="ce", chunk_mb=ch))
        for c in ring_zc:
            for name, d in (("write", "d2h"), ("read", "h2d"), ("bidir", "bidir")):
                R[f"zerocopy_{name}_ctas{c}_conc_ring{rmb:g}"] = (CopyRoute, dict(direction=d, mode="conc", engine="zc",
                                                                                  ctas=c, ring_mb=rmb))
    return R


def select(registry, patterns, skip=""):
    pats = [p for p in patterns.split(",") if p]
    skips = [p for p in skip.split(",") if p]
    return [n for n in registry if any(fnmatch.fnmatch(n, p) for p in pats)
            and not any(fnmatch.fnmatch(n, p) for p in skips)]


# ======================================================================== measurement

def make_input(ctx, n, dtype, seed):
    g = torch.Generator().manual_seed(seed * 100 + ctx.rank)
    return torch.randn(n, generator=g).to(dtype).to(ctx.dev)


def nccl_reference(x):
    ref = x.clone()
    dist.all_reduce(ref)  # default (NCCL) group
    return ref


def placement(ctx, route):
    """Page placement of this rank's own region of every host buffer the route holds, gathered over ranks.
    Returns (per-rank {buffer: {'N0': pages, ...}}, ok). ok is False when numa=local was asked for but a rank's
    pages are mostly not on its GPU's node; that is
    also printed as a WARNING by the rank concerned. 'off_node' lists buffers whose pages are mostly off the GPU's
    node in any mode (expected for ranks 2/3 with numa=default; until 2026-10-21 only 'bad' existed and was only
    filled for numa=local, so default-mode rows read as '0 off-node')."""
    mine = {k: v.region_nodes() for k, v in vars(route).items() if isinstance(v, hostmem.SharedHostBuffer)}
    node = ctx.numa_info.get("gpu_numa_node")
    bad, off = [], []
    if node is not None:
        for k, pages in mine.items():
            if pages and max(pages, key=pages.get) != f"N{node}":
                off.append(k)
                if ctx.numa == "local":
                    bad.append(k)
                    print(f"[routes] WARNING rank {ctx.rank}: numa=local but {type(route).__name__}.{k} pages are "
                          f"{pages}, GPU is on node {node}", flush=True)
    per_rank = ctx.gather({"gpu_node": node, "pages": mine, "bad": bad, "off_node": off})
    return per_rank, not any(r["bad"] for r in per_rank)


def run_once(ctx, route, x, active=None):
    """One synchronised run; returns this rank's time in ms (None if not active)."""
    route.reset(x)
    torch.cuda.synchronize()
    ctx.barrier()
    if active is not None and ctx.rank not in active:
        return None
    s, e = _ev(), _ev()
    with torch.cuda.stream(ctx.main):
        s.record()
        route.run()
        e.record()
    e.synchronize()
    return s.elapsed_time(e)


def check_numerics(ctx, name, route, x, ref, dtype_name):
    """Run once with all ranks, compare, raise everywhere if any rank is off."""
    run_once(ctx, route, x)
    torch.cuda.synchronize()
    exact = route.kind in ("copy", "allgather")
    err = route.check() if exact else rel_err(route.output(), ref)
    errs = ctx.gather(err)
    tol = 0.0 if exact else TOL[dtype_name]
    if not all(e <= tol for e in errs):
        msg = f"NUMERICS FAIL {name} n={route.n} {dtype_name}: per-rank err {errs} > tol {tol}"
        if ctx.rank == 0:
            print(msg, flush=True)
        raise RuntimeError(msg)
    return {"metric": {"copy": "bit-exact copy", "allgather": "bit-exact vs inputs gathered over gloo"}.get(
                route.kind, "normwise rel err vs NCCL all_reduce"),
            "max_err": max(errs), "tol": tol}


def time_route(ctx, route, x, reps, warmup):
    """Timed repetitions. Returns per-rep max-over-ranks times, per-rank times, and per-rank phases."""
    world = ctx.world
    active_sets = [[r] for r in range(world)] if route.mode == "alone" else [list(range(world))]
    rep_max, rep_ranks, phases = [], [], []
    for i in range(warmup + reps):
        per_rank = [None] * world
        ph = [None] * world
        for act in active_sets:
            t = run_once(ctx, route, x, act)
            p = route.phases() if t is not None else None
            for r, (tr, pr) in enumerate(ctx.gather((t, p))):
                if tr is not None:
                    per_rank[r], ph[r] = tr, pr
        if i >= warmup:
            rep_ranks.append(per_rank)
            rep_max.append(max(per_rank))
            phases.append(ph)
    return rep_max, rep_ranks, phases


def summarize(name, route, size_bytes, dtype_name, numa, rep_max, rep_ranks, phases, numerics, reps, warmup):
    row = {"route": name, "kind": route.kind, "mode": route.mode, "params": route.params,
           "size_bytes": size_bytes, "size_mb": size_bytes / MB, "n": route.n, "dtype": dtype_name, "numa": numa,
           "reps": reps, "warmup": warmup, "rep_max_ms": rep_max, "rep_per_rank_ms": rep_ranks, **stats(rep_max),
           "per_rank_median_ms": [statistics.median(r[k] for r in rep_ranks) for k in range(len(rep_ranks[0]))],
           "numerics": numerics}
    med_s = row["median_ms"] / 1e3
    if route.kind == "allreduce":
        w = len(rep_ranks[0])
        row["algbw_GBps"] = size_bytes / med_s / 1e9
        row["busbw_GBps"] = row["algbw_GBps"] * 2 * (w - 1) / w  # nccl-tests convention
    elif route.kind == "allgather":
        w = len(rep_ranks[0])
        row["output_bytes"] = size_bytes * w  # size_bytes = per-rank contribution
        row["algbw_GBps"] = size_bytes * w / med_s / 1e9
        row["busbw_GBps"] = row["algbw_GBps"] * (w - 1) / w  # nccl-tests convention for all_gather
    else:
        row["GBps"] = route.bytes_moved() / med_s / 1e9  # per GPU (alone: slowest GPU; conc: slowest of 4 at once)
    if phases and phases[0] and phases[0][0]:
        row["phases_median_ms"] = {k: [statistics.median(p[r][k] for p in phases) for r in range(len(phases[0]))]
                                   for k in phases[0][0]}
    return row


def write_outputs(out, tag, doc):
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"routes_{tag}.json"), "w") as f:
        json.dump(doc, f, separators=(",", ":"), default=str)  # compact: slurm/common.sh copies back only < 5 MB
    lines = [f"# routes {tag}", "", f"host {doc['meta'].get('hostname')} job {doc['meta'].get('slurm_job_id')} "
             f"dtype {doc['args']['dtype']} numa {doc['args']['numa']}", "",
             "| route | MB | median ms | min | max | GB/s (alg or per-GPU) |", "|---|---|---|---|---|---|"]
    for r in doc["results"]:
        bw = r.get("algbw_GBps", r.get("GBps"))
        lines.append(f"| {r['route']} | {r['size_mb']:g} | {r['median_ms']:.3f} | {r['min_ms']:.3f} | "
                     f"{r['max_ms']:.3f} | {bw:.2f} |")
    if doc.get("skipped"):
        lines += ["", "Skipped: " + "; ".join(doc["skipped"])]
    with open(os.path.join(out, f"summary_{tag}.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


def add_common_args(p):
    p.add_argument("--out", required=True, help="output directory (the sbatch passes $SCR)")
    p.add_argument("--tag", default=None, help="file name tag (default: dtype_numa)")
    p.add_argument("--routes", default="*", help="comma-separated fnmatch patterns over registry names")
    p.add_argument("--skip", default="", help="comma-separated patterns to exclude")
    p.add_argument("--sizes", default="1,2,4,8,16,25,32,64,100", help="MB list")
    p.add_argument("--dtype", default="fp32", choices=list(DTYPES))
    p.add_argument("--numa", default="local", choices=["local", "default"])
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--reps-small", type=int, default=20, help="reps for sizes <= 4 MB")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--chunk-mb", default="1,4,16", help="ce_staged chunk sizes (one route per value)")
    p.add_argument("--cpu-threads", default="4,8,16,32", help="cpu_reduce total threads over all ranks")
    # NCCL's log shows 2 coll channels (graph search 1, duplicated): only max_ctas=1 actually cuts the budget
    p.add_argument("--nccl-ctas", default="1,4,8,16,32", help="max_ctas variants")
    p.add_argument("--nccl-minch", default="2,4,8", help="min_ctas variants")
    p.add_argument("--zc-ctas", default="1,4,16,sm", help="zero-copy CTA counts ('sm' = all SMs)")
    p.add_argument("--pipe-chunk-mb", default="2", help="pipelined cpu_reduce chunk sizes (one route per value)")
    p.add_argument("--ring-mb", default="", help="reused host staging ring sizes in MB (power of two); empty = off")
    p.add_argument("--ring-slots", type=int, default=4, help="ring slots: copy-engine piece = ring / slots")
    p.add_argument("--ring-zc-ctas", default="sm", help="CTA counts of the zero-copy ring routes")
    p.add_argument("--allgather", action="store_true", help="also register allgather_nccl (size = per-rank part)")
    p.add_argument("--list", action="store_true", help="print the selected route names and exit")
    p.add_argument("--check-only", action="store_true", help="numerics checks only, no timing")
    return p


def init(args):
    """Process group (NCCL default + gloo control plane), device, NUMA binding, extension build."""
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    allowed_cpus = len(os.sched_getaffinity(0))  # before any binding: the job's CPU set
    dist.init_process_group("nccl", device_id=torch.device("cuda", local))
    ctx = Ctx(args)
    ctx.allowed_cpus = allowed_cpus
    ctx.numa_info = (hostmem.numa_bind(ctx.rank, ctx.world, ctx.dev, ctx.gloo) if args.numa == "local"
                     else {"bound": False, "allowed_cpus": allowed_cpus, "gpu_numa_node": hostmem.gpu_numa_node(ctx.dev),
                           "allowed_cpus_per_node": hostmem.allowed_cpus_per_node()})
    from bench.kernels import build
    t = time.time()
    build(ctx.rank, ctx.gloo)
    if ctx.rank == 0:
        print(f"[routes] extension ready in {time.time() - t:.1f}s; world={ctx.world} sm={ctx.sm_count} "
              f"cpus={allowed_cpus} numa={args.numa}", flush=True)
    return ctx


def main(argv=None):
    args = add_common_args(argparse.ArgumentParser(description=__doc__.split("\n")[0])).parse_args(argv)
    ctx = init(args)
    registry = build_registry(args, ctx.sm_count, ctx.allowed_cpus)
    names = select(registry, args.routes, args.skip)
    tag = args.tag or f"{args.dtype}_{args.numa}"
    if args.list:
        if ctx.rank == 0:
            print("\n".join(names))
        dist.destroy_process_group()
        return
    from env.meta import collect_meta
    doc = {"meta": collect_meta() if ctx.rank == 0 else None, "args": vars(args),
           "env": {"numa_per_rank": ctx.gather(ctx.numa_info), "sm_count": ctx.sm_count,
                   "allowed_cpus": ctx.allowed_cpus, "gpu": torch.cuda.get_device_name(ctx.dev),
                   "nccl_env": {k: v for k, v in sorted(os.environ.items()) if k.startswith("NCCL_")}},
           "skipped": [f"cpu_reduce_t{t} (> {ctx.allowed_cpus} CPUs)" for t in parse_list(args.cpu_threads, int)
                       if t > ctx.allowed_cpus],
           "results": []}
    dtype = DTYPES[args.dtype]
    es = torch.finfo(dtype).bits // 8
    inputs = {}  # MB -> (x, NCCL reference), built once per size (fixed seed)
    for name in names:
        cls, params = registry[name]
        route = cls(ctx, **params)
        for mb in parse_list(args.sizes):
            size_bytes = int(mb * MB)
            n = size_bytes // es
            if mb not in inputs:
                x = make_input(ctx, n, dtype, args.seed)
                inputs[mb] = (x, nccl_reference(x))
            x, ref = inputs[mb]
            route.setup(n, dtype)
            numerics = check_numerics(ctx, name, route, x, ref, args.dtype)
            pages, pages_ok = placement(ctx, route)
            if not args.check_only:
                reps = args.reps_small if mb <= 4 else args.reps
                rep_max, rep_ranks, phases = time_route(ctx, route, x, reps, args.warmup)
                row = summarize(name, route, size_bytes, args.dtype, args.numa, rep_max, rep_ranks, phases,
                                numerics, reps, args.warmup)
                row["placement"], row["placement_ok"] = pages, pages_ok
                if ctx.rank == 0:
                    bw = row.get("algbw_GBps", row.get("GBps"))
                    print(f"[routes] {name:28s} {mb:6g} MB  {row['median_ms']:8.3f} ms "
                          f"[{row['min_ms']:.3f}, {row['max_ms']:.3f}]  {bw:6.2f} GB/s", flush=True)
                doc["results"].append(row)
            elif ctx.rank == 0:
                print(f"[routes] numerics ok {name:28s} {mb:6g} MB err {numerics['max_err']:.2e}", flush=True)
            route.teardown()
        route.close()
        torch.cuda.empty_cache()
        if ctx.rank == 0 and doc["results"]:
            write_outputs(args.out, tag, doc)  # after every route: a timeout keeps what finished
    ctx.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    sys.exit(main())
