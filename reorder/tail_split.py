"""Split the tied-embedding gradient tail of GPT-2 DDP.

    handle = tail_split.TailSplit(model, process_group, head_transport="nccl", lookup_mode="allgather")
    ddp = DDP(model, ...)              # the tied weight is ignored by DDP: not in any bucket
    handle.bind(ddp, tracer=None)      # lets the handle see no_sync() (and stamp a bucket trace)
    # train.py: --model-transform reorder.tail_split:apply --model-transform-arg lookup_mode=allgather ...

With tied wte / lm_head, W.grad = dW_head + dW_lookup:
  dW_head   = dlogits^T h          dense V x d, exists at the START of backward (lm_head is the first node)
  dW_lookup = scatter_add(idx, dX0) only B*T rows touched, exists at the END of backward
Stock DDP puts W in the last bucket, which can only start after dW_lookup, so ~150 MB is exposed after backward.
Here W is removed from DDP's buckets and its gradient is reduced in two pieces:
  1. HeadFn.backward computes dW_head (same GEMM and dtype as stock: fp16 under autocast, fp32 otherwise), folds it
     into one fp32 V x d buffer `buf`, divides by world size and launches an async all-reduce of it right away.
  2. LookupFn.backward, on the sync micro-step, all-gathers the per-token output grads dX0 (dtype as autograd hands
     them: fp32, the embedding output is not autocast) and the token ids. lookup_mode='dense' instead scatter-adds
     locally into a second V x d buffer and all-reduces it; 'auto' picks allgather while B*T*N/2 < V (the gather
     moves (N-1)*B*T*d per rank, the ring all-reduce ~2(N-1)/N*V*d).
  3. A queue_callback at the end of backward waits on both, adds the gathered rows with the stock embedding
     backward kernel (aten.embedding_dense_backward: deterministic, so every rank computes the same bits and
     parameters never drift apart) scaled by 1/N, and sets W.grad = buf. Result == DDP's averaged gradient up to
     fp32 summation order.
Gradient accumulation: on no_sync micro-steps (ddp.require_backward_grad_sync False) both pieces are accumulated
locally into `buf` (head: copy_/add_, lookup: index_add_); on the sync micro-step that buffer is what the early
all-reduce sends, so communication per optimizer step is one early all-reduce + one late all-gather. Unlike stock
no_sync, W.grad stays unset until the sync micro-step's backward has finished.

Options (also --model-transform-arg K=V):
  head_transport  nccl     : the process group handed in (train.py: the default group, shared with DDP's buckets:
                             DDP's first buckets queue behind the 154 MB all-reduce on that communicator)
                  nccl_sep : a second process group (dist.new_group(), same backend) so DDP's bucket all-reduces and
                             the head all-reduce run on separate communicators
                  cpu_pipe : NOT IMPLEMENTED. bench.routes.CpuReducePipelinedRoute.run() spins the host thread on
                             shared-memory flags until the reduction is done; called from the autograd thread it
                             would stall the rest of backward for ~36 ms, and a helper thread hits the GIL hand-off
                             floor recorded in routes.py. Needs a C++/no-GIL progress
                             thread; left for later.
  head_dtype      fp32 (default) | fp16: all-reduce the head piece in fp16 (pre-divided by N, like DDP's
                  fp16_compress_hook); the lookup gather stays in its autograd dtype unless lookup_dtype=fp16.
  lookup_dtype    fp32 (default) | fp16: all-gather the per-token output grads in fp16 (halves the late gather;
                  lossy like fp16_compress); they are upcast to fp32 before the scatter-add.
  lookup_mode     allgather (default) | dense | auto
  lookup_coalesce false (default) | true: allgather only. Group IDs and exchange unique counts in forward;
                  sum local rows in fp32 in backward, pad to the largest rank's count, gather one row per ID.
                  fp16 scales only large sums down by a per-row power of two, sends the scale with the ID,
                  then restores the sum in fp32. This prevents an otherwise finite per-token gather overflowing
                  just because IDs repeat, without dividing small sums into fp16 underflow.
                  Count exchange/unique's dynamic output require host synchronization, deliberately in forward.
Assumptions: every rank has the same number of tokens per micro-step (true for train.py); one forward + one backward
per micro-step; the tied weight is identical on every rank at bind() (DDP does not broadcast ignored parameters, so
TailSplit broadcasts it from rank 0 once at construction). Buffers are allocated on the first backward (or when the
token count changes) and reused: fp32 V x d `buf` (+ fp16 V x d under autocast, + fp32 V x d in dense mode) and the
gather buffers N*B*T x d and N*B*T. At 124M mb 8 that is ~154 + 77 + 100 MB; DDP's buckets shrink by 154 MB.
Note: the head piece is a plain V x d GEMM output; a peer-write epilogue could replace step 1's
all-reduce without touching the rest.
"""
import types

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

HEAD_TRANSPORTS = ("nccl", "nccl_sep", "cpu_pipe")
LOOKUP_MODES = ("allgather", "dense", "auto")
HEAD_DTYPES = ("fp32", "fp16")

_gather = getattr(dist, "all_gather_single", None) or dist.all_gather_into_tensor


def lookup_prefers_allgather(tokens_per_rank, world, vocab):
    """Byte crossover: all-gather receives (N-1)*T*d per rank, ring all-reduce moves 2(N-1)/N*V*d."""
    return tokens_per_rank * world / 2 < vocab


class _HeadFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, handle):
        dev = x.device.type
        cdtype = torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else weight.dtype
        with torch.autocast(dev, enabled=False):
            x_c, w_c = x.to(cdtype), weight.to(cdtype)
            out = F.linear(x_c, w_c)
        ctx.x_c, ctx.w_c, ctx.x_dtype, ctx.handle = x_c, w_c, x.dtype, handle
        return out

    @staticmethod
    def backward(ctx, g):
        h = ctx.handle
        x_c, w_c = ctx.x_c, ctx.w_c
        ctx.x_c = ctx.w_c = None
        d = x_c.shape[-1]
        g2 = g.reshape(-1, g.shape[-1]).to(w_c.dtype)
        x2 = x_c.reshape(-1, d)
        with torch.autocast(g.device.type, enabled=False):
            gx = (g2 @ w_c).view(*g.shape[:-1], d).to(ctx.x_dtype)
            h._head_backward(g2, x2)
        return gx, None, None


class _LookupFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, idx, weight, handle, prepared):
        with torch.autocast(idx.device.type, enabled=False):
            out = F.embedding(idx, weight)
        ctx.idx, ctx.handle, ctx.prepared = idx, handle, prepared
        return out

    @staticmethod
    def backward(ctx, g):
        ctx.handle._lookup_backward(ctx.idx, g, ctx.prepared)
        ctx.idx = ctx.prepared = None
        return None, None, None, None


class TailSplit:
    def __init__(self, model, process_group=None, head_transport="nccl", lookup_mode="allgather", head_dtype="fp32",
                 lookup_dtype="fp32", lookup_coalesce=False):
        if head_transport not in HEAD_TRANSPORTS:
            raise ValueError(f"head_transport {head_transport!r} not in {HEAD_TRANSPORTS}")
        if head_transport == "cpu_pipe":
            raise NotImplementedError("head_transport=cpu_pipe: CpuReducePipelinedRoute.run() blocks the host until "
                                      "done (see module docstring); not wired into autograd yet")
        if lookup_mode not in LOOKUP_MODES:
            raise ValueError(f"lookup_mode {lookup_mode!r} not in {LOOKUP_MODES}")
        if head_dtype not in HEAD_DTYPES:
            raise ValueError(f"head_dtype {head_dtype!r} not in {HEAD_DTYPES}")
        if lookup_dtype not in HEAD_DTYPES:
            raise ValueError(f"lookup_dtype {lookup_dtype!r} not in {HEAD_DTYPES}")
        if isinstance(lookup_coalesce, str):
            if lookup_coalesce.lower() not in ("true", "false"):
                raise ValueError("lookup_coalesce must be true or false")
            lookup_coalesce = lookup_coalesce.lower() == "true"
        if not isinstance(lookup_coalesce, bool):
            raise ValueError("lookup_coalesce must be true or false")
        if lookup_coalesce and lookup_mode != "allgather":
            raise ValueError("lookup_coalesce requires lookup_mode=allgather")
        self.lookup_coalesce = lookup_coalesce
        self.lookup_dtype = lookup_dtype
        wte, head = model.transformer.wte, model.lm_head
        if head.weight is not wte.weight:
            raise ValueError("tail_split needs tied weights: model.lm_head.weight is model.transformer.wte.weight")
        if getattr(head, "bias", None) is not None:
            raise ValueError("tail_split: lm_head with bias is not supported")
        self.weight = W = wte.weight
        self.vocab, self.dim = W.shape
        self.pg = process_group if process_group is not None else dist.group.WORLD
        self.world = dist.get_world_size(self.pg)
        self.head_transport, self.lookup_mode, self.head_dtype = head_transport, lookup_mode, head_dtype
        self.pg_head = dist.new_group() if head_transport == "nccl_sep" else self.pg
        # every module/param name that points at W: DDP filters names before deduplicating tied params
        names = [f"{mn}.{pn}" if mn else pn for mn, m in model.named_modules()
                 for pn, p in m.named_parameters(recurse=False) if p is W]
        DDP._set_params_and_buffers_to_ignore_for_model(
            model, sorted(set(names) | set(getattr(model, "_ddp_params_and_buffers_to_ignore", []))))
        self.ignored_names = names
        with torch.no_grad():  # DDP does not broadcast ignored parameters
            dist.broadcast(W.data, src=dist.get_global_rank(self.pg, 0), group=self.pg)
        handle = self
        def lookup_forward(mod, idx):
            # Do not communicate during validation / inference. no_sync's forward flag is authoritative too.
            prepared = handle._prepare_lookup(idx) if torch.is_grad_enabled() else None
            return _LookupFn.apply(idx, mod.weight, handle, prepared)

        wte.forward = types.MethodType(lookup_forward, wte)
        head.forward = types.MethodType(lambda mod, x: _HeadFn.apply(x, mod.weight, handle), head)
        self.ddp, self.tracer = None, None
        # buffers (lazy, reused)
        self.buf = self.buf16 = self.dense = self.all_dx = self.all_idx = None
        self.local_sum = self.send_dx = self.send_idx = None
        self._gather_dx = self._gather_idx = None
        self._unique_count = self._all_unique_counts = None
        self.lookup_stats = []
        # per optimizer step state
        self._fresh = True        # next head backward starts a new accumulation
        self._micro_sync = None   # sync flag of the current micro-step (set by the head backward)
        self._head_work = self._look_work = None
        self._look_mode_now = None
        self._stream = None
        self.counts = {"sync_steps": 0, "micro_steps": 0, "allgather": 0, "dense": 0, "realloc_buf": 0}
        self._trace_rows, self._cur = [], None

    # -- wiring --------------------------------------------------------------------------------
    def bind(self, ddp=None, tracer=None):
        """ddp: read ddp.require_backward_grad_sync (no_sync) in backward. tracer: train.bucket_trace.BucketTracer,
        when armed the handle stamps its own collectives on the same clock (see report())."""
        self.ddp, self.tracer = ddp, tracer
        return self

    def _is_sync(self):
        return True if self.ddp is None else bool(self.ddp.require_backward_grad_sync)

    def _armed(self):
        return self.tracer is not None and self.tracer.armed

    def _stamp(self, key):
        if self._cur is not None:
            self._cur[key] = self.tracer._stamp()

    def _stamp_on_done(self, work, key):
        if self._cur is None:
            return
        cur, tr = self._cur, self.tracer

        def cb(f):
            cur[key] = tr._stamp()
            return None

        work.get_future().then(cb)

    # -- backward pieces ---------------------------------------------------------------------------
    def _prepare_lookup(self, idx):
        """One forward/backward at a time. No backward host count readback."""
        if not self.lookup_coalesce or not self._is_sync():
            return None
        ids, inverse = torch.unique(idx.reshape(-1), sorted=True, return_inverse=True)
        if self._unique_count is None:
            self._unique_count = torch.empty(1, dtype=torch.int64, device=idx.device)
            self._all_unique_counts = torch.empty(self.world, dtype=torch.int64, device=idx.device)
        self._unique_count.fill_(ids.numel())
        _gather(self._all_unique_counts, self._unique_count, group=self.pg)
        sizes = self._all_unique_counts.tolist()  # required dynamic shape readback, charged to forward
        n = max(1, max(sizes))
        dtype = torch.float16 if self.lookup_dtype == "fp16" else torch.float32
        # Grow-only buffers. All collectives use contiguous active prefixes, independent of the capacity.
        if self.send_dx is None or self.send_dx.shape[0] < n:
            self.local_sum = torch.empty(n, self.dim, dtype=torch.float32, device=idx.device)
            self.send_dx = torch.empty(n, self.dim, dtype=dtype, device=idx.device)
            self.send_idx = torch.empty(n, 2, dtype=torch.int64, device=idx.device)
            self.all_dx = torch.empty(n * self.world, self.dim, dtype=dtype, device=idx.device)
            self.all_idx = torch.empty(n * self.world, 2, dtype=torch.int64, device=idx.device)
        self._gather_dx, self._gather_idx = self.all_dx[:n * self.world], self.all_idx[:n * self.world]
        meta = self.send_idx[:n]
        meta.zero_()  # ID 0 with multiplier 0 masks padding, without dynamic indexing in backward
        meta[:ids.numel(), 0].copy_(ids)
        meta[:ids.numel(), 1].fill_(1)
        self._record_lookup_stats(idx.numel(), sizes, n, dtype, 16, 8)
        return ids, inverse, n

    def _record_lookup_stats(self, tokens, sizes, n, dtype, id_bytes, count_bytes):
        element_bytes = {torch.float16: 2, torch.float32: 4, torch.float64: 8}[dtype]
        payload = n * (self.dim * element_bytes + id_bytes)
        self.lookup_stats.append({
            "tokens_per_rank": tokens, "unique_counts": sizes, "padded_rows_per_rank": n,
            "payload_bytes_per_rank": payload, "metadata_bytes_per_rank": count_bytes,
            # Algorithmic all-gather traffic: receive (and ring-send) (N-1)*input bytes per rank.
            # Includes padded rows, IDs, row scaling counts and the forward count collective; excludes NCCL headers.
            "received_bytes_per_rank": (self.world - 1) * (payload + count_bytes),
        })

    def _alloc_bufs(self, dev, cdtype):
        W = self.weight
        if self.buf is None:
            self.buf = torch.empty(W.shape, dtype=torch.float32 if W.dtype != torch.float64 else W.dtype, device=dev)
        need16 = cdtype != self.buf.dtype or self.head_dtype == "fp16"
        if need16 and self.buf16 is None:
            self.buf16 = torch.empty(W.shape, dtype=cdtype if cdtype != self.buf.dtype else torch.float16, device=dev)

    def _head_backward(self, g2, x2):
        """g2: (B*T, V) logits grad, x2: (B*T, d) head input, both in the forward compute dtype."""
        W = self.weight
        sync = self._is_sync()
        self._micro_sync = sync
        self.counts["micro_steps"] += 1
        if sync and self._armed():
            self._cur = {"t0": self.tracer.t0}
        else:
            self._cur = None
        self._stamp("head_bwd_start")
        self._alloc_bufs(g2.device, g2.dtype)
        if self._fresh and W.grad is not None and W.grad.data_ptr() == self.buf.data_ptr():
            # the caller kept last step's W.grad (no set_to_none): don't overwrite it, accumulate into it at the end
            self.buf = torch.empty_like(self.buf)
            self.counts["realloc_buf"] += 1
        buf = self.buf
        if g2.dtype == buf.dtype:
            if self._fresh:
                torch.mm(g2.t(), x2, out=buf)
            else:
                buf.addmm_(g2.t(), x2)
        else:  # autocast: fp16 GEMM as in stock, then into the fp32 accumulator
            torch.mm(g2.t(), x2, out=self.buf16)
            buf.copy_(self.buf16) if self._fresh else buf.add_(self.buf16)
        self._fresh = False
        if not sync:
            return
        self.counts["sync_steps"] += 1
        if g2.is_cuda:
            self._stream = torch.cuda.current_stream(g2.device)
        if self.head_dtype == "fp16":
            torch.mul(buf, 1.0 / self.world, out=self.buf16)
            send = self.buf16
        else:
            buf.mul_(1.0 / self.world)
            send = buf
        self._stamp("head_launch")
        self._head_work = dist.all_reduce(send, group=self.pg_head, async_op=True)
        self._stamp_on_done(self._head_work, "head_done")
        torch.autograd.Variable._execution_engine.queue_callback(self._finalize)

    def _lookup_backward(self, idx, g, prepared=None):
        if self._micro_sync is None:
            raise RuntimeError("tail_split: embedding backward without a preceding lm_head backward")
        sync, self._micro_sync = self._micro_sync, None
        g2 = g.reshape(-1, self.dim)
        ids = idx.reshape(-1)
        if g2.dtype != self.buf.dtype:
            g2 = g2.to(self.buf.dtype)
        if not sync:
            self.buf.index_add_(0, ids, g2)  # local only: it goes through the next all-reduce
            return
        self._stamp("lookup_bwd_start")
        mode = self.lookup_mode
        if mode == "auto":
            mode = "allgather" if lookup_prefers_allgather(ids.numel(), self.world, self.vocab) else "dense"
        self._look_mode_now = mode
        self.counts[mode] += 1
        if mode == "allgather":
            if self.lookup_coalesce:
                if prepared is None:
                    raise RuntimeError("tail_split: missing forward token grouping on sync micro-step")
                unique, inverse, n = prepared
                sums = self.local_sum[:n]
                sums.zero_()
                sums.index_add_(0, inverse, g2.float())
                if self.lookup_dtype == "fp16":
                    # Sum in fp32 BEFORE casting. Scale only large rows; dividing all rows by occurrence
                    # count would underflow small residuals after cancellation. Powers of two add no
                    # rounding beyond the fp16 cast. All range decisions stay on-device in the tail.
                    active = sums[:unique.numel()]
                    peaks = active.abs().amax(dim=1).clamp_min_(32768.0)
                    scales = torch.pow(2.0, (peaks.log2() - 15).ceil()).clamp_max_(2.0 ** 62)
                    active.div_(scales.unsqueeze(1))
                    self.send_idx[:unique.numel(), 1].copy_(scales)
                self.send_dx[:n].copy_(sums)
                self._stamp("lookup_launch")
                w1 = _gather(self._gather_idx, self.send_idx[:n], group=self.pg, async_op=True)
                w2 = _gather(self._gather_dx, self.send_dx[:n], group=self.pg, async_op=True)
                self._look_work = (w1, w2)
                self._stamp_on_done(w2, "lookup_done")
                return
            n = ids.numel()
            if self.lookup_dtype == "fp16":
                g2 = g2.half()
            if self.all_dx is None or self.all_dx.shape[0] != n * self.world or self.all_dx.dtype != g2.dtype:
                self.all_dx = torch.empty(n * self.world, self.dim, dtype=g2.dtype, device=g2.device)
                self.all_idx = torch.empty(n * self.world, dtype=ids.dtype, device=ids.device)
            self._record_lookup_stats(n, None, n, g2.dtype, ids.element_size(), 0)
            self._stamp("lookup_launch")
            w1 = _gather(self.all_idx, ids.contiguous(), group=self.pg, async_op=True)
            w2 = _gather(self.all_dx, g2.contiguous(), group=self.pg, async_op=True)
            self._look_work = (w1, w2)
        else:
            if self.dense is None:
                self.dense = torch.empty_like(self.buf)
            self.dense.zero_()
            self.dense.index_add_(0, ids, g2, alpha=1.0 / self.world)
            self._stamp("lookup_launch")
            self._look_work = (dist.all_reduce(self.dense, group=self.pg, async_op=True),)
        self._stamp_on_done(self._look_work[-1], "lookup_done")

    def _reconstruct_lookup(self):
        """Deterministic reconstruction from rank-ordered rows; caller waits for both gathers first."""
        if self.lookup_coalesce:
            dx = self._gather_dx.to(self.buf.dtype)
            # Avoid mutating the receive buffer even if the communication dtype already equals buf.dtype.
            dx = dx * self._gather_idx[:, 1:2]
            ids = self._gather_idx[:, 0].contiguous()
        else:
            dx = self.all_dx if self.all_dx.dtype == self.buf.dtype else self.all_dx.to(self.buf.dtype)
            ids = self.all_idx
        return torch.ops.aten.embedding_dense_backward(dx, ids, self.vocab, -1, False)

    def _finalize(self):
        if self._stream is not None:
            with torch.cuda.stream(self._stream):
                self._finalize_inner()
        else:
            self._finalize_inner()

    def _finalize_inner(self):
        if self._look_work is None:
            raise RuntimeError("tail_split: sync backward finished without the embedding backward")
        buf = self.buf
        self._head_work.wait()
        if self.head_dtype == "fp16":
            buf.copy_(self.buf16)
        for w in self._look_work:
            w.wait()
        if self._look_mode_now == "allgather":
            # stock kernel, deterministic: identical inputs on every rank -> identical gradients
            rows = self._reconstruct_lookup()
            buf.add_(rows, alpha=1.0 / self.world)
        else:
            buf.add_(self.dense)
        W = self.weight
        if W.grad is None:
            W.grad = buf
        else:
            W.grad.add_(buf)
        self._stamp("finalize_end")
        if self._cur is not None:
            self._cur["mode"] = self._look_mode_now
            self._trace_rows.append(self._cur)
        self._cur = None
        self._head_work = self._look_work = None
        self._fresh = True

    # -- reporting -----------------------------------------------------------------------------
    def report(self):
        """Static config + counters + traced steps (ms since the bucket tracer's step origin)."""
        if self.weight.is_cuda:
            torch.cuda.synchronize()
        rows = []
        for r in self._trace_rows:
            t0 = r["t0"]
            row = {"mode": r.get("mode")}
            for k, v in r.items():
                if k in ("t0", "mode"):
                    continue
                row[k + "_ms"] = t0.elapsed_time(v) if hasattr(t0, "elapsed_time") else (v - t0) * 1e3
            rows.append(row)
        es = 4
        nbytes = lambda t: t.numel() * t.element_size() if t is not None else 0  # noqa: E731
        return {
            "transform": "reorder.tail_split",
            "head_transport": self.head_transport, "lookup_mode": self.lookup_mode, "head_dtype": self.head_dtype,
            "lookup_dtype": self.lookup_dtype, "lookup_coalesce": self.lookup_coalesce,
            "world": self.world, "vocab": self.vocab, "dim": self.dim, "ignored_names": self.ignored_names,
            "head_allreduce_bytes": self.vocab * self.dim * (2 if self.head_dtype == "fp16" else es),
            "gather_bytes_per_rank": self.lookup_stats[-1]["payload_bytes_per_rank"] if self.lookup_stats else 0,
            "lookup_stats": self.lookup_stats,
            "buffer_bytes": sum(nbytes(t) for t in (self.buf, self.buf16, self.dense, self.all_dx, self.all_idx,
                                                     self.local_sum, self.send_dx, self.send_idx,
                                                     self._unique_count, self._all_unique_counts)),
            "counts": dict(self.counts), "trace": rows,
        }


def parse_kv(kv):
    out = {}
    for k, v in (kv or {}).items():
        if k not in ("head_transport", "lookup_mode", "head_dtype", "lookup_dtype", "lookup_coalesce"):
            raise ValueError(f"tail_split: unknown option {k!r}")
        out[k] = v
    return out


def apply(model, process_group, args=None):
    """train.py --model-transform entry point: fn(model, process_group, args) -> handle."""
    kv = getattr(args, "model_transform_kv", None) or {}
    return TailSplit(model, process_group, **parse_kv(kv))
