"""dz: ZeRO-2 with persistent weight replicas and a delta-compressed weight all-gather.

    st = delta_z.wrap(model, bits="8", block=128, param_dtype=torch.float16)   # model params become replica views
    opt = st.optimizer(lr, impl="fused")   # AdamW over this rank's fp32 master shards; step() also broadcasts
    scaler = zero2.ShardScaler(dev)        # found_inf all-reduced over the shards

Why: zero2's forward is link-bound by the per-block fp16 weight all-gather. Here every rank keeps a
full replica of the weights between steps (fp16 blocks, fp32 root = wte/lm_head, wpe, ln_f, as zero2 runs them), so
forward/backward gather nothing. Per group (root + one per block, each a flat buffer padded to world*block):
  backward  : when all of a group's grads have accumulated, reduce-scatter its flat grad (fp16 under fp16 autocast,
              divided by world before/after the sum exactly as FSDP2 does) on a comm stream; the owner keeps its 1/N
              shard as an fp32 master grad.
  optimizer : AdamW on the fp32 master shards (decay on dim>=2 params as train.make_optimizer: each group is laid out
              [dim>=2 | dim<2 | pad], so a shard is a decay prefix + a no-decay suffix, two AdamW params).
  broadcast : delta = master - replica[my shard] is quantized (bits 8: int8 with one fp32 absmax/127 scale per `block`
              elements, = 1/2 + 1/64 of the fp16 bytes; bits 4: int4 in [-7, 7], two's-complement nibbles, two per
              byte (element 2i in the low nibble), one fp32 absmax/7 scale per block, = 1/4 + 1/64; bits 16: fp16
              delta), all-gathered, and a third stream adds
              each group's dequantized delta (fp32 math) into every replica, owner included, so replicas stay bitwise
              identical and the quantization residual is carried into the next delta (error feedback). bits "off":
              all-gather the master cast to the replica dtype (= zero2's bytes).
  pipeline  : per unit of `coalesce` consecutive groups in forward order (root, h.0, ...): fused AdamW on the unit's
              shards and its encode on the main stream, then its all-gather (one NCCL call per unit) on the comm stream,
              so the root's gather starts after the root's update only. Per-unit AdamW instances keep per-tensor state
              and step counts as one optimizer would (bit-exact, tested). Forward pre-hooks wait only for their group.
On CUDA the int8 and int4 codecs are two fused Triton kernels each (PAIA_DZ_TRITON=0: torch ops). track=N: every N
broadcasts record max|delta| and max|master - replica| per group (host syncs; rank 0 prints the max over ranks).
check=N: every N broadcasts compare per-group replica checksums across ranks (fp64 sum, sum of squares, int64
sum of the raw bits).
defer=K: the last K blocks' grads (first out of backward, needed last in the next forward) skip the backward
reduce-scatter; their full local fp16 grads are kept and, at the end of step(), the comm stream (after the other
units' all-gathers) reduce-scatters, unscales, AdamW-steps, encodes and all-gathers them while the next forward runs;
their pre-hooks wait as usual, so the math is exactly defer=0's. Their inf check is local, in backward (|g| beyond
what the fp16 sum can hold, or non-finite), folded into ShardScaler's all-reduced flag through a dummy grad.
grad accumulation (K micro-steps per optimizer step): every backward reduce-scatters as above; the first one after
opt.zero_grad() writes the owner's fp32 master grad, later ones add to it (fp32), so no full local grad copy is
kept. The optimizer step, encode and all-gather run once per opt.step(); pre-hooks in micro-steps 2..K wait on
nothing new. zero_grad() (not step(): a ShardScaler-skipped step never calls it) starts the next accumulation.
defer needs one backward per step (raises otherwise). Activation checkpointing (GPT(checkpoint=True)) works as is:
the recompute re-fires the block's pre-hook (a no-op wait), grads still reach each param once. Not combinable with
reorder/tail_split.
stale=K (1-step stale gradients for the first K units, forward order: root = wte/wpe/ln_f, then h.0, ...): their
grads come out of backward last, so their reduce-scatter is the tail the optimizer waits for, and their update and
all-gather are first on the next forward's critical path. With stale=K they skip the backward reduce-scatter (full
local fp16 grads kept); step() updates them with the PREVIOUS step's reduced grads (rescaled to this step's loss
scale for ShardScaler), all-gathers them first, and only then reduce-scatters this step's grads for them on the comm
stream, where it overlaps the other units' updates and the next forward. Not exact SGD for those units (one step of
staleness, as Pipe-SGD / SAPipe do per layer); step 1 updates them with a zero grad. Needs grad_accum 1, defer 0.
PAIA_DZ_NOSYNC=1 (timing floor only, training is wrong): reduce-scatter and all-gather are replaced by local copies
of the same size, so compute, codec and optimizer run as usual with no communication.
"""
import contextlib
import os

import torch
import torch.distributed as dist
from torch.autograd import Variable

_RS = getattr(dist, "reduce_scatter_single", None) or dist.reduce_scatter_tensor
_AG = getattr(dist, "all_gather_single", None) or dist.all_gather_into_tensor
BITS = ("8", "4", "16", "off")
QBITS = ("8", "4")  # blockwise-quantized deltas
TINY = torch.finfo(torch.float32).tiny
try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice
except ImportError:  # pragma: no cover
    triton = None


class _Group:
    def __init__(self, name, params, rep_dtype, red_dtype, world, rank, block, dev, pg):
        params = [p for p in params if p.dim() >= 2] + [p for p in params if p.dim() < 2]
        self.name, self.params, self.dtype, self.red = name, params, rep_dtype, red_dtype
        self.numel = sum(p.numel() for p in params)
        n_dec = sum(p.numel() for p in params if p.dim() >= 2)
        q = world * block
        self.P = -(-self.numel // q) * q
        self.S = self.P // world
        self.lo = rank * self.S
        full = torch.zeros(self.P, dtype=torch.float32, device=dev)
        self.offs, off = {}, 0
        for p in params:
            full[off:off + p.numel()].copy_(p.detach().reshape(-1))
            self.offs[p], off = off, off + p.numel()
        # identical start on every rank even if seeding differed
        dist.broadcast(full, 0 if pg is None else dist.get_global_rank(pg, 0), group=pg)
        self.rep = full.to(rep_dtype)
        self.master = full[self.lo:self.lo + self.S].clone()
        self.mgrad = torch.zeros_like(self.master)
        k = min(max(n_dec - self.lo, 0), self.S)
        self.opt_params = [(t, g, wd) for t, g, wd in ((self.master[:k], self.mgrad[:k], 0.1),
                                                       (self.master[k:], self.mgrad[k:], 0.0)) if t.numel()]
        for p in params:  # parameters become views of the replica (dtype changes to rep_dtype)
            p.data = self.rep[self.offs[p]:self.offs[p] + p.numel()].view(p.shape)
        self.flat, self.cnt, self.done, self.event = None, 0, False, None
        self.acc = False  # mgrad already holds this step's grads from an earlier micro-step: add, don't overwrite

    def mine(self):
        return self.rep[self.lo:self.lo + self.S]


class DeltaZ:
    def __init__(self, model, bits="8", block=128, param_dtype=torch.float32, process_group=None, track=0,
                 coalesce=1, check=0, defer=0, stale=0, root_alone=False, grad_bits=16, grad_sr=False):
        if str(bits) not in BITS:
            raise ValueError(f"dz: bits {bits!r} not in {BITS}")
        if int(grad_bits) not in (8, 16):
            raise ValueError(f"dz: grad_bits {grad_bits!r} must be 16 (NCCL reduce-scatter) or 8 (int8 all-to-all)")
        self.bits, self.block, self.pg, self.track, self.check = str(bits), block, process_group, int(track), int(check)
        self.mismatches = 0
        ns = os.environ.get("PAIA_DZ_NOSYNC", "0")  # timing floors only (training is wrong): 1 = no collectives,
        # rs / ag = only that side replaced by a local copy; root = only the root group's RS; half / halftail = the
        # RS moves half the bytes (first half of each shard reduce-scattered, rest local): a ceiling for an int8 RS,
        # for every group / only unit 0's groups (those that finish last in backward). Transport probes (training
        # approximately right): a2a = the gradient reduce-scatter as an fp16 all-to-all + local sum; a2a8 = the same
        # with an int8 payload (blockwise absmax scales, no error feedback; ZeRO++ qgZ-style) + dequantise-sum
        if ns not in ("0", "1", "rs", "ag", "root", "half", "halftail", "a2a", "a2a8"):
            raise ValueError(f"PAIA_DZ_NOSYNC={ns!r}: use 0, 1, rs, ag, root, half, halftail, a2a or a2a8")
        self.nosync = {"0": "", "1": "rs+ag"}.get(ns, ns)
        self.ag_pad = os.environ.get("PAIA_DZ_AG_PAD", "1") != "0"
        # int8/int4 + pad: quantize each group straight into its 16-byte-aligned slot of one unit buffer. 
        # PAIA_DZ_PACK=cat: pad each payload, then concatenate (two extra copies; A/B only)
        self.pack_direct = os.environ.get("PAIA_DZ_PACK", "direct") != "cat"
        self.ag_cs_pool = os.environ.get("PAIA_DZ_AG_POOL", "") == "cs"
        if int(grad_bits) == 8:  # int8 gradient reduce-scatter: same path as the a2a8 probe
            if self.nosync not in ("", "a2a8"):
                raise ValueError(f"dz: grad_bits 8 with PAIA_DZ_NOSYNC={ns!r}")
            self.nosync = "a2a8"
        self.grad_bits = 8 if self.nosync == "a2a8" else 16
        self.g8_fuse = os.environ.get("PAIA_DZ_G8_FUSE", "1") != "0"  # 0: pre-fusion int8 path (A/B only)
        # stochastic rounding of the int8 gradient codes (unbiased: E[code * scale] = grad); seeded per step, group
        # and rank, so every rank draws different noise and reruns are reproducible
        self.grad_sr = bool(grad_sr)
        if self.grad_sr and self.grad_bits != 8:
            raise ValueError("dz: grad_sr (stochastic rounding) needs grad_bits 8")
        # PAIA_DZ_GDIAG=a:b -> for backwards a..b (0-based, = loss_curve index at grad-accum 1) rank 0 prints per group the reduced
        # gradient's norm and, for grad_bits 8, its error against an fp16 all-to-all + fp32 sum of the same
        # gradients (an extra all-to-all per group: diagnostic runs only)
        gd = os.environ.get("PAIA_DZ_GDIAG", "")
        self.gdiag = tuple(int(v) for v in gd.split(":")) if gd else None
        if self.gdiag is not None and len(self.gdiag) != 2:
            raise ValueError(f"PAIA_DZ_GDIAG={gd!r}: use a:b")
        self.scaler, self.stale_scale, self._stale_ready = None, None, False
        self._bwd_scale, self._stale_pending = None, False  # loss scale of the last backward; stale flats held
        self.world, self.rank = dist.get_world_size(process_group), dist.get_rank(process_group)
        dev = next(model.parameters()).device
        cuda = dev.type == "cuda"
        self.cs = torch.cuda.Stream(dev) if cuda else None  # grad reduce-scatter, quantize, weight all-gather
        self.ds = torch.cuda.Stream(dev) if cuda else None  # dequant + replica add
        self.triton = (cuda and triton is not None and block & (block - 1) == 0
                       and os.environ.get("PAIA_DZ_TRITON", "1") != "0")
        # FSDP2's fp16 reduce-scatter divides by ~sqrt(world) before and after the sum (_get_gradient_divide_factors)
        self.pre = 1
        if param_dtype == torch.float16:
            while self.world % self.pre == 0 and self.world / self.pre > self.pre:
                self.pre *= 2
        self.post = self.world / self.pre
        blocks = list(model.transformer.h)
        in_blocks = {p for b in blocks for p in b.parameters()}
        root = [p for p in model.parameters() if p not in in_blocks]
        mk = lambda name, ps, dt: _Group(name, ps, dt, param_dtype, self.world, self.rank, block, dev,
                                         process_group)
        self.groups = [mk("root", root, torch.float32)] + [mk(f"h.{i}", list(b.parameters()), param_dtype)
                                                            for i, b in enumerate(blocks)]
        if not 0 <= defer <= len(blocks):
            raise ValueError(f"dz: defer {defer} not in [0, {len(blocks)}]")
        n = len(self.groups) - defer
        for g in self.groups:
            g.deferred = g in self.groups[n:]
        first = 1 if root_alone else 0  # root_alone: unit 0 = [root], then the blocks in units of `coalesce`
        self.units = [self.groups[:1]] * first + \
            [self.groups[i:min(i + coalesce, n)] for i in range(first, n, coalesce)] + \
            [self.groups[i:i + coalesce] for i in range(n, len(self.groups), coalesce)]  # deferred: own units
        if not 0 <= stale <= len(self.units) or (stale and defer):
            raise ValueError(f"dz: stale {stale} must be in [0, {len(self.units)}] and needs defer 0")
        self.n_stale = stale
        for i, u in enumerate(self.units):
            for g in u:
                g.stale = i < stale
                if g.stale:
                    g.mgrad_next = torch.zeros_like(g.mgrad)  # this step's reduced grad, consumed next step
        # a deferred group's local |g| above this could overflow the fp16 sum (inf only shows after the reduce)
        self.thr = 65504.0 * self.pre / self.world if param_dtype == torch.float16 else float("inf")
        self.flag = torch.zeros(1, device=dev)  # ShardScaler sees flag.grad = inf if a deferred grad is bad
        self._dflag = None
        self._queued, self.n_bcast = False, 0
        self.n_bwd = 0  # backwards finished (= loss_curve index of the current one at grad-accum 1)
        self.stats = []  # track: per tracked broadcast, this rank's [(group, max|delta|, max|master - replica|)]
        for g, mod in zip(self.groups, [model] + blocks):
            mod.register_forward_pre_hook(lambda m, a, g=g: self._wait(g))
            for p in g.params:
                p.register_post_accumulate_grad_hook(lambda p, g=g: self._on_grad(g, p))

    def _on(self, stream):
        return torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext()

    def _wait(self, g):
        if g.event is not None:
            torch.cuda.current_stream().wait_event(g.event)

    # -- backward: per-group reduce-scatter -----------------------------------------------------------------------
    def _on_grad(self, g, p):
        if not self._queued:
            Variable._execution_engine.queue_callback(self._final)
            self._queued = True
            self._dflag = torch.zeros((), dtype=torch.bool, device=p.device)
        if g.flat is None:
            g.flat = torch.empty(g.P, dtype=g.red, device=p.device)
            g.flat[g.numel:].zero_()
        o = g.offs[p]
        g.flat[o:o + p.numel()].copy_(p.grad.reshape(-1))
        p.grad = None
        g.cnt += 1
        if g.cnt == len(g.params):
            self._dispatch(g)

    def _dispatch(self, g):
        if g.deferred:
            self._hold(g)
        elif g.stale:
            if g.acc:
                raise ValueError(f"dz: stale group {g.name} got a second backward before zero_grad(); "
                                 "stale needs grad_accum 1")
            g.cnt, g.done, g.acc = 0, True, True  # keep g.flat; reduce-scattered in step() after the all-gathers
            self._stale_pending = True
        else:
            self._reduce(g)

    def _hold(self, g):
        if g.acc:
            raise ValueError(f"dz: deferred group {g.name} got a second backward before zero_grad(); "
                             "defer needs grad_accum 1")
        g.cnt, g.done, g.acc = 0, True, True
        self._dflag |= ~(g.flat.abs().amax() < self.thr)  # NaN and inf compare False

    def _reduce(self, g):
        flat, g.flat, g.cnt, g.done = g.flat, None, 0, True
        add, g.acc = g.acc, True
        if self.cs is not None:
            self.cs.wait_stream(torch.cuda.current_stream())
            flat.record_stream(self.cs)
        with self._on(self.cs):
            self._rs(g, flat, add)

    def _rs(self, g, flat, add=False, dst=None):
        dst = g.mgrad if dst is None else dst
        with torch.profiler.record_function(f"dz_rs_{g.name}"):
            diag = self.gdiag is not None and self.gdiag[0] <= self.n_bwd <= self.gdiag[1]
            if self.nosync == "a2a8" and self.g8_fuse:
                # int8 path, fused: the blockwise codes are invariant to a power-of-two pre-divide, so the whole
                # 1/world goes into the dequantise-sum kernel, which accumulates in fp32 and writes (or adds) straight
                # into the fp32 dst: no flat.div_, no fp16 `out`, no out.div_ / dst.add_ passes
                seed = self._sr_seed(g) if self.grad_sr else None
                send = gquantize(flat.view(self.world, g.S), self.block, self.triton, sr_seed=seed)
                recv = torch.empty_like(send)
                dist.all_to_all_single(recv, send, group=self.pg)
                if diag:
                    out = torch.empty(g.S, dtype=torch.float32, device=flat.device)
                    gdequant_sum(recv, out, g.S, self.block, self.triton)
                    self._gdiag(g, flat, out)
                    dst.add_(out, alpha=1 / self.world) if add else torch.mul(out, 1 / self.world, out=dst)
                else:
                    gdequant_sum(recv, dst, g.S, self.block, self.triton, scale=1 / self.world, add=add)
                return
            if self.pre != 1:
                flat.div_(self.pre)
            out = torch.empty(g.S, dtype=g.red, device=flat.device)
            if "rs" in self.nosync or (self.nosync == "root" and g.name == "root"):
                out.copy_(flat[self.rank * g.S:(self.rank + 1) * g.S])
            elif self.nosync == "half" or (self.nosync == "halftail" and g in self.units[0]):
                h = g.S // 2
                part = flat.view(self.world, g.S)[:, :h].contiguous()
                _RS(out[:h], part.view(-1), group=self.pg)
                out[h:].copy_(flat[self.rank * g.S + h:(self.rank + 1) * g.S])
            elif self.nosync == "a2a":
                recv = torch.empty_like(flat)
                dist.all_to_all_single(recv, flat, group=self.pg)
                out.copy_(recv.view(self.world, g.S).float().sum(0))
            elif self.nosync == "a2a8":  # unfused int8 path (PAIA_DZ_G8_FUSE=0, timing A/B only)
                seed = self._sr_seed(g) if self.grad_sr else None
                send = gquantize(flat.view(self.world, g.S), self.block, self.triton, sr_seed=seed)
                recv = torch.empty_like(send)
                dist.all_to_all_single(recv, send, group=self.pg)
                gdequant_sum(recv, out, g.S, self.block, self.triton)
            else:
                _RS(out, flat, group=self.pg)
            if diag:
                self._gdiag(g, flat, out)
            # one pass: dst (+)= out / post (post is a power of two for world 4, so the same values as dividing in
            # out's dtype first)
            if add:
                dst.add_(out, alpha=1 / self.post)
            elif self.post != 1:
                torch.mul(out, 1 / self.post, out=dst)
            else:
                dst.copy_(out)

    def _sr_seed(self, g):
        if not hasattr(self, "_gidx"):
            self._gidx = {id(x): i for i, x in enumerate(self.groups)}
        return (self.n_bwd * 1000003 + self._gidx[id(g)] * 7919 + self.rank * 104729 + 12345) % 2147483647

    def _gdiag(self, g, flat, out):
        """Diagnostic (PAIA_DZ_GDIAG): reduced-gradient norm and, for the int8 path, the error vs an fp16 all-to-all
        with an fp32 sum. Values are loss-scaled sums over ranks (fp16 path: divided by self.pre; relative numbers are
        scale-free)."""
        if self.nosync == "a2a8":
            r16 = torch.empty_like(flat)
            dist.all_to_all_single(r16, flat, group=self.pg)
            ref = r16.view(self.world, g.S).float().sum(0)
        else:
            ref = out.float()
        e = out.float() - ref
        fin = torch.isfinite(ref).all() & torch.isfinite(out.float()).all()
        sums = torch.stack([torch.nan_to_num(ref).square().sum(), torch.nan_to_num(e).square().sum(),
                            (~fin).double().float()])
        maxs = torch.stack([torch.nan_to_num(e).abs().max(), torch.nan_to_num(ref).abs().max()])
        dist.all_reduce(sums, group=self.pg)
        dist.all_reduce(maxs, op=dist.ReduceOp.MAX, group=self.pg)
        if self.rank == 0:
            a, b, nf = sums.tolist()
            m_e, m_r = maxs.tolist()
            print(f"[dz-gdiag] step {self.n_bwd} group {g.name} norm {a ** 0.5:.6e} rel_err "
                  f"{(b / a) ** 0.5 if a > 0 else float('nan'):.4e} max_err/max {m_e / m_r if m_r > 0 else float('nan'):.4e} "
                  f"nonfinite_ranks {int(nf)}", flush=True)

    def stale_rs(self):
        """step(), after all the all-gathers (or zero_grad() when the scaler skipped the step): reduce-scatter this
        backward's grads of the stale groups into mgrad_next on the comm stream (consumed by the next step).
        Remembers the loss scale they carry. Running it on a skipped step too keeps one overflowed stale grad from
        skipping every later step (it would otherwise stay in mgrad_next)."""
        self._stale_pending = False
        self.stale_scale = self._bwd_scale
        if self.cs is not None:
            self.cs.wait_stream(torch.cuda.current_stream())
        with self._on(self.cs):
            for u in self.units[:self.n_stale]:
                for g in u:
                    flat, g.flat = g.flat, None
                    if self.cs is not None:
                        flat.record_stream(self.cs)
                    self._rs(g, flat, dst=g.mgrad_next)
        self._stale_ready = True

    def deferred_step(self, units, opts, inv):
        """On the comm stream, after the other units' all-gathers: reduce-scatter, unscale (inv: the scale this
        backward used), AdamW and send each deferred unit."""
        if self.cs is not None:
            self.cs.wait_stream(torch.cuda.current_stream())
            if inv is not None:
                inv.record_stream(self.cs)
        with self._on(self.cs):
            for u, o in zip(units, opts):
                for g in u:
                    flat, g.flat = g.flat, None
                    if self.cs is not None:
                        flat.record_stream(self.cs)
                    self._rs(g, flat)
                    if inv is not None:
                        g.mgrad.mul_(inv)  # = ShardScaler's unscale of the other groups' grads
                    for t, gr, _ in g.opt_params:
                        t.grad = gr
                o.step()
                self.send(u)

    def flush(self):
        """Make the current stream see every pending replica update (deferred units included)."""
        if self.cs is not None:
            torch.cuda.current_stream().wait_stream(self.cs)
            torch.cuda.current_stream().wait_stream(self.ds)

    def _final(self):
        self._queued = False
        for g in self.groups:
            if not g.done:  # a group whose params got no (or partial) grads: reduce what there is, keep ranks in step
                if g.flat is None:
                    g.flat = torch.zeros(g.P, dtype=g.red, device=g.rep.device)
                self._dispatch(g)
            g.done = False
        self.n_bwd += 1
        if self.cs is not None:
            torch.cuda.current_stream().wait_stream(self.cs)
        sc = self.scaler
        self._bwd_scale = sc._scale.clone() if sc is not None and sc.enabled else None
        if self.n_stale:  # the previous step's reduced grads, in this backward's loss scale (ShardScaler unscales)
            ratio = (sc._scale / self.stale_scale) if (self._stale_ready and self.stale_scale is not None) else None
            for u in self.units[:self.n_stale]:
                for g in u:
                    if not self._stale_ready:
                        g.mgrad.zero_()
                    elif ratio is not None:
                        torch.mul(g.mgrad_next, ratio, out=g.mgrad)
                    else:
                        g.mgrad.copy_(g.mgrad_next)
        for g in self.groups:
            for t, gr, _ in ([] if g.deferred else g.opt_params):  # deferred: grads attached in deferred_step
                t.grad = gr
        self.flag.grad = torch.where(self._dflag, float("inf"), 0.0).reshape(1)

    # -- after the optimizer step: delta all-gather into every replica ---------------------------------------------
    def _encode(self, g):
        if self.bits == "off":
            return g.master.to(g.dtype)
        if self.bits == "16":
            return (g.master - g.mine().float()).half()
        if self.bits in QBITS:
            return quantize(g.master, g.mine(), self.block, self.triton, bits=int(self.bits))
        raise ValueError(f"dz: bits {self.bits!r}")

    def broadcast(self):
        """All units in one shot (the optimizer has already stepped every shard)."""
        self.begin()
        for u in self.units:
            self.send(u)
        self.finish()

    def begin(self):
        if self.cs is not None:
            torch.cuda.current_stream().wait_stream(self.ds)  # encode reads the replica (already true via pre-hooks)
        self._dmax = [] if self.track and self.n_bcast % self.track == 0 else None
        self.n_bcast += 1

    def send(self, unit):
        """Encode `unit` on the current stream (after its update), all-gather it on the comm stream, add on ds."""
        cuda = self.cs is not None
        if self._dmax is not None:
            self._dmax += [(g.master - g.mine().float()).abs().max() for g in unit]
        direct = self.bits == "off" and len(unit) == 1  # gather straight into the replica
        # int8 / int4 payloads are S (S/2) + S/32 bytes per group: pad each to 16 bytes so every group's slice and
        # every rank's chunk of the gathered buffer stay 16-byte aligned (PAIA_DZ_AG_PAD=0: off, A/B only)
        pad = self.bits in QBITS and self.ag_pad
        if pad and self.pack_direct:
            bits = int(self.bits)
            sizes = [_qbytes(g.S, self.block, bits) for g in unit]
            pl = torch.empty(sum(n + (-n) % 16 for n in sizes), dtype=torch.uint8, device=unit[0].master.device)
            o = 0
            for g, n in zip(unit, sizes):  # pad bytes stay uninitialised: sent, never decoded
                quantize(g.master, g.mine(), self.block, self.triton, bits=bits, out=pl[o:o + n])
                o += n + (-n) % 16
        else:
            pls = [self._encode(g).view(-1) for g in unit]
            sizes = [x.numel() * x.element_size() for x in pls]
            if direct:
                pl = pls[0]
            else:
                us = [_pad16(x.view(torch.uint8)) if pad else x.view(torch.uint8) for x in pls]
                pl = torch.cat(us) if len(us) > 1 else us[0]
        # allocate the gathered buffer from the compute stream's pool: a separate comm-stream pool fragments memory
        # near the ceiling. PAIA_DZ_AG_POOL=cs: comm-stream allocation (A/B only)
        buf = None
        if not direct and not self.ag_cs_pool:
            buf = torch.empty(self.world, pl.numel(), dtype=torch.uint8, device=pl.device)
        if cuda:
            self.cs.wait_stream(torch.cuda.current_stream())
            pl.record_stream(self.cs)
            if buf is not None:
                buf.record_stream(self.cs)
        name = unit[0].name if len(unit) == 1 else f"{unit[0].name}-{unit[-1].name}"
        with self._on(self.cs), torch.profiler.record_function(f"dz_ag_{name}"):
            if direct:
                buf = unit[0].rep
            elif buf is None:
                buf = torch.empty(self.world, pl.numel(), dtype=torch.uint8, device=pl.device)
            if "ag" in self.nosync:
                if not direct:
                    buf.copy_(pl.view(1, -1).expand(self.world, -1))
            else:
                _AG(buf.view(-1), pl, group=self.pg)
            ev = self.cs.record_event() if cuda else None
        if direct:
            unit[0].event = ev
            return
        if cuda:
            self.ds.wait_event(ev)
            buf.record_stream(self.ds)  # freed (back to its pool) once its adds have run
        o = 0
        for g, n in zip(unit, sizes):
            with self._on(self.ds), torch.profiler.record_function(f"dz_add_{g.name}"):
                self._decode(g, buf[:, o:o + n])
                g.event = self.ds.record_event() if cuda else None
            o += n + ((-n) % 16 if pad else 0)

    def _decode(self, g, b):
        """b: uint8 [world, bytes] column slice of the gathered buffer holding group g's payloads."""
        if self.bits == "off":
            g.rep.view(self.world, -1).copy_(b.view(g.dtype))
        elif self.bits == "16":
            g.rep.copy_(b.view(torch.float16).reshape(-1).float().add_(g.rep))
        elif self.bits in QBITS:
            dequant_add(g.rep, b, g.S, self.block, self.triton, bits=int(self.bits))
        else:
            raise ValueError(f"dz: bits {self.bits!r}")

    def finish(self):
        if self._dmax is not None:
            self._track(self._dmax)
        if self.check and self.n_bcast % self.check == 0:
            self._check()

    def _check(self):
        """Replicas must be bitwise identical on every rank: compare checksums (MIN == MAX over ranks)."""
        self.flush()
        f = torch.stack([torch.stack([g.rep.double().sum(), g.rep.double().square().sum()]) for g in self.groups])
        i = torch.stack([g.rep.view(torch.int16 if g.rep.element_size() == 2 else torch.int32).long().sum()
                         for g in self.groups])
        bad = torch.zeros(len(self.groups), dtype=torch.bool, device=f.device)
        for t in (f, i):
            lo, hi = t.clone(), t.clone()
            dist.all_reduce(lo, op=dist.ReduceOp.MIN, group=self.pg)
            dist.all_reduce(hi, op=dist.ReduceOp.MAX, group=self.pg)
            bad |= (lo != hi).view(len(self.groups), -1).any(1)
        bad = bad.tolist()
        self.mismatches += sum(bad)
        if self.rank == 0:
            for g, b in zip(self.groups, bad):
                if b:
                    print(f"[dz-check] MISMATCH step {self.n_bcast} group {g.name}", flush=True)
            if not any(bad):
                print(f"[dz-check] ok step {self.n_bcast}", flush=True)

    def _track(self, dmax):
        self.flush()
        err = [(g.master - g.mine().float()).abs().max() for g in self.groups]
        t = torch.stack(dmax + err).float()
        self.stats.append(list(zip([g.name for g in self.groups], *t.view(2, -1).tolist())))
        dist.all_reduce(t, op=dist.ReduceOp.MAX, group=self.pg)
        if self.rank == 0:
            d, e = t.view(2, -1).tolist()
            w = max(range(1, len(e)), key=e.__getitem__, default=0)
            print(f"[dz-track] step {self.n_bcast} max|master-replica| root {e[0]:.3e} blocks {self.groups[w].name} "
                  f"{e[w]:.3e} | max|delta| root {d[0]:.3e} blocks {max(d[1:], default=0):.3e}", flush=True)

    def payload_bytes(self, g):
        """Bytes one rank contributes to group g's all-gather (x world = bytes every rank receives)."""
        if self.bits == "off":
            return g.S * g.rep.element_size()
        if self.bits == "16":
            return g.S * 2
        if self.bits in QBITS:
            return code_bytes(g.S, int(self.bits)) + g.S // self.block * 4
        raise ValueError(f"dz: bits {self.bits!r}")

    def optimizer(self, lr, impl="fused", pipeline=True):
        return DZOptimizer(self, lr, impl, pipeline)

    def report(self):
        return {"bits": self.bits, "block": self.block, "groups": len(self.groups),
                "codec": "triton" if self.triton else "torch", "coalesce": max(len(u) for u in self.units),
                "units": [[g.name for g in u] for u in self.units[:3]],
                "defer": sum(g.deferred for g in self.groups), "stale_units": self.n_stale,
                "stale_groups": [g.name for g in self.groups if g.stale], "nosync": self.nosync,
                "grad_bits": self.grad_bits, "grad_sr": self.grad_sr, "g8_fuse": self.g8_fuse, "ag_pad": self.ag_pad,
                "pack_direct": self.pack_direct,
                "a2a_pad": os.environ.get("PAIA_DZ_A2A_PAD", "1") != "0",
                "grad_divide": [self.pre, self.post],
                "replica_dtype_blocks": str(self.groups[-1].dtype), "reduce_dtype": str(self.groups[0].red),
                "gather_bytes_per_rank_per_step": sum(self.payload_bytes(g) for g in self.groups),
                "padded_params": sum(g.P for g in self.groups)}


# -- int8 codec: payload per rank = [int8 q (S) | fp32 scale per block (S/block*4 bytes)] --------------------------
ROWS = 8  # quantization blocks per Triton program

if triton is not None:
    @triton.jit
    def _quant_k(m_ptr, r_ptr, q_ptr, s_ptr, nb, BLOCK: tl.constexpr, ROWS: tl.constexpr):
        rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        offs = rows[:, None] * BLOCK + tl.arange(0, BLOCK)[None, :]
        mask = rows[:, None] < nb
        d = tl.load(m_ptr + offs, mask=mask, other=0.0) - tl.load(r_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        s = tl.math.div_rn(tl.max(tl.abs(d), axis=1), 127.0)  # IEEE division, as torch: bitwise-equal codes
        q = libdevice.rint(tl.math.div_rn(d, tl.maximum(s, 1.1754943508222875e-38)[:, None]))
        tl.store(q_ptr + offs, tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8), mask=mask)
        tl.store(s_ptr + rows, s, mask=rows < nb)

    @triton.jit
    def _deq_add_k(rep_ptr, q_ptr, s_ptr, nb, n_rows, q_stride, s_stride, BLOCK: tl.constexpr, ROWS: tl.constexpr):
        rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)  # global block index over [world, S/BLOCK]
        w = rows // nb
        b = rows - w * nb
        rmask = rows < n_rows
        mask = rmask[:, None]
        cols = tl.arange(0, BLOCK)[None, :]
        s = tl.load(s_ptr + w * s_stride + b, mask=rmask, other=0.0)
        q = tl.load(q_ptr + (w * q_stride + b * BLOCK)[:, None] + cols, mask=mask, other=0).to(tl.float32)
        offs = rows[:, None] * BLOCK + cols
        r = tl.load(rep_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(rep_ptr + offs, (r + q * s[:, None]).to(rep_ptr.dtype.element_ty), mask=mask)

    # int4: codes q in [-7, 7] as two's-complement nibbles, byte j of a block = q[2j] | q[2j+1] << 4 (a zero byte
    # decodes to a zero delta); sign extension of a nibble x: ((x & 15) ^ 8) - 8
    @triton.jit
    def _quant4_k(m_ptr, r_ptr, q_ptr, s_ptr, nb, BLOCK: tl.constexpr, ROWS: tl.constexpr):
        rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        offs = rows[:, None] * BLOCK + tl.arange(0, BLOCK)[None, :]
        mask = rows[:, None] < nb
        d = tl.load(m_ptr + offs, mask=mask, other=0.0) - tl.load(r_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        s = tl.math.div_rn(tl.max(tl.abs(d), axis=1), 7.0)
        q = libdevice.rint(tl.math.div_rn(d, tl.maximum(s, 1.1754943508222875e-38)[:, None]))
        q = tl.minimum(tl.maximum(q, -7.0), 7.0).to(tl.int32) & 15
        lo, hi = tl.split(tl.reshape(q, (ROWS, BLOCK // 2, 2)))
        boffs = rows[:, None] * (BLOCK // 2) + tl.arange(0, BLOCK // 2)[None, :]
        tl.store(q_ptr + boffs, (lo | (hi << 4)).to(tl.uint8), mask=mask)
        tl.store(s_ptr + rows, s, mask=rows < nb)

    @triton.jit
    def _deq4_add_k(rep_ptr, q_ptr, s_ptr, nb, n_rows, q_stride, s_stride, BLOCK: tl.constexpr, ROWS: tl.constexpr):
        rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)  # global block index over [world, S/BLOCK]
        w = rows // nb
        b = rows - w * nb
        rmask = rows < n_rows
        mask = rmask[:, None]
        s = tl.load(s_ptr + w * s_stride + b, mask=rmask, other=0.0)
        v = tl.load(q_ptr + (w * q_stride + b * (BLOCK // 2))[:, None] + tl.arange(0, BLOCK // 2)[None, :],
                    mask=mask, other=0).to(tl.int32)
        q = tl.interleave(((v & 15) ^ 8) - 8, (((v >> 4) & 15) ^ 8) - 8).to(tl.float32)
        offs = rows[:, None] * BLOCK + tl.arange(0, BLOCK)[None, :]
        r = tl.load(rep_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(rep_ptr + offs, (r + q * s[:, None]).to(rep_ptr.dtype.element_ty), mask=mask)


if triton is not None:
    @triton.jit
    def _gquant_k(x_ptr, q_ptr, s_ptr, nb, nbw, row_bytes, S, seed, BLOCK: tl.constexpr, ROWS: tl.constexpr,
                  SR: tl.constexpr):
        rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)  # global block index over [world, S/BLOCK]
        rmask = rows < nb
        cols = tl.arange(0, BLOCK)[None, :]
        x = tl.load(x_ptr + rows[:, None] * BLOCK + cols, mask=rmask[:, None], other=0.0).to(tl.float32)
        # + sum(x * 0): NaN if the block holds a NaN or inf, so a non-finite gradient stays non-finite after the
        # sum (the GradScaler must still see it; tl.max alone may drop NaN)
        s = tl.math.div_rn(tl.max(tl.abs(x), axis=1), 127.0) + tl.sum(x * 0.0, axis=1)
        y = tl.math.div_rn(x, tl.maximum(s, 1.1754943508222875e-38)[:, None])
        if SR:  # stochastic rounding: floor(y + u), u ~ U[0, 1), so E[q] = y (|y| <= 127 keeps q in range)
            q = libdevice.floor(y + tl.rand(seed, rows[:, None] * BLOCK + cols))
        else:
            q = libdevice.rint(y)
        w = rows // nbw
        b = rows - w * nbw
        tl.store(q_ptr + (w * row_bytes + b * BLOCK)[:, None] + cols,
                 tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8), mask=rmask[:, None])
        tl.store(s_ptr + w * (row_bytes // 4) + S // 4 + b, s, mask=rmask)

    @triton.jit
    def _gdeq_sum_k(q_ptr, s_ptr, o_ptr, nbw, row_bytes, S, scale, WORLD: tl.constexpr, BLOCK: tl.constexpr,
                    ROWS: tl.constexpr, ADD: tl.constexpr):
        b = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        bmask = b < nbw
        cols = tl.arange(0, BLOCK)[None, :]
        acc = tl.zeros((ROWS, BLOCK), dtype=tl.float32)
        for w in tl.static_range(WORLD):
            sc = tl.load(s_ptr + w * (row_bytes // 4) + S // 4 + b, mask=bmask, other=0.0)
            q = tl.load(q_ptr + (w * row_bytes + b * BLOCK)[:, None] + cols, mask=bmask[:, None], other=0)
            acc += q.to(tl.float32) * sc[:, None]
        acc = acc * scale
        offs = b[:, None] * BLOCK + cols
        if ADD:
            acc += tl.load(o_ptr + offs, mask=bmask[:, None], other=0.0).to(tl.float32)
        tl.store(o_ptr + offs, acc.to(o_ptr.dtype.element_ty), mask=bmask[:, None])


def grow_bytes(S, block):
    """Bytes per destination rank in the gradient payload, padded to 16 so every chunk of the all-to-all is
    16-byte aligned (S/block odd would otherwise leave chunks 4 bytes off). PAIA_DZ_A2A_PAD=0
    turns the padding off (A/B only)."""
    n = S + S // block * 4
    return n if os.environ.get("PAIA_DZ_A2A_PAD", "1") == "0" else -(-n // 16) * 16


def _pad16(x):
    """uint8 1-D payload -> padded with zeros to a multiple of 16 bytes (no copy if already aligned)."""
    r = (-x.numel()) % 16
    return x if r == 0 else torch.cat([x, x.new_zeros(r)])


def gquantize(x, block, use_triton=False, sr_seed=None):
    """Gradient chunks [world, S] (any float dtype) -> uint8 [world, grow_bytes]: per destination rank the int8
    codes of its chunk, one fp32 absmax/127 scale per block, then padding (the all-gather payload layout + pad).
    sr_seed: None = round to nearest; an int = stochastic rounding with that seed (Triton and torch draw different
    noise for the same seed; each is deterministic)."""
    world, S = x.shape
    out = torch.zeros(world, grow_bytes(S, block), dtype=torch.uint8, device=x.device)
    if use_triton:
        nb = world * S // block
        _gquant_k[(triton.cdiv(nb, ROWS),)](x, out.view(torch.int8), out.view(torch.float32), nb, S // block,
                                            out.shape[1], S, 0 if sr_seed is None else int(sr_seed), BLOCK=block,
                                            ROWS=ROWS, SR=sr_seed is not None)
        return out
    v = x.float().view(world, -1, block)
    sc = v.abs().amax(2, keepdim=True) / 127 + (v * 0).sum(2, keepdim=True)
    y = v / sc.clamp_min(TINY)
    if sr_seed is None:
        y = y.round_()
    else:
        gen = torch.Generator(device=x.device).manual_seed(int(sr_seed))
        y = (y + torch.rand(y.shape, generator=gen, device=x.device)).floor_()
    out[:, :S].view(torch.int8).copy_(y.clamp_(-127, 127).view(world, S))
    out[:, S:S + S // block * 4].view(torch.float32).copy_(sc.view(world, -1))
    return out


def gdequant_sum(buf, out, S, block, use_triton=False, scale=1.0, add=False):
    """uint8 [world, grow_bytes(S, block)] received chunks (codes, scales, padding) -> out[S] = scale * (sum over
    ranks of q * s), accumulated in fp32 and cast once to out's dtype; add=True: out += that instead."""
    if use_triton:
        nbw = S // block
        _gdeq_sum_k[(triton.cdiv(nbw, ROWS),)](buf.view(torch.int8), buf.view(torch.float32), out, nbw,
                                               buf.shape[1], S, float(scale), WORLD=buf.shape[0], BLOCK=block,
                                               ROWS=ROWS, ADD=bool(add))
    else:
        r = dequantize(buf[:, :S + S // block * 4], S, block).view(buf.shape[0], S).sum(0)
        if scale != 1.0:
            r.mul_(scale)
        out.copy_(r + out.float() if add else r)


def code_bytes(S, bits):
    """Bytes of the codes of S elements (int8: S, int4: S/2)."""
    return S if bits == 8 else S // 2


def _qbytes(S, block, bits):
    """payload bytes of one group: codes (S int8 or S/2 int4 bytes) + one fp32 scale per block."""
    return code_bytes(S, bits) + S // block * 4


def quantize(master, rep, block, use_triton=False, bits=8, out=None):
    """fp32 master shard [S], replica slice [S] -> uint8 payload [codes | fp32 scale per block]: int8
    round((master - rep)/s), s = absmax/127; bits 4: int4 nibbles, s = absmax/7 (layout above _quant4_k).
    out: optional uint8 [payload bytes] to write into (its offset must keep the scales 4-byte aligned)."""
    S = master.numel()
    if out is None:
        out = torch.empty(_qbytes(S, block, bits), dtype=torch.uint8, device=master.device)
    elif out.numel() != _qbytes(S, block, bits):
        raise ValueError(f"dz: quantize out has {out.numel()} bytes, need {_qbytes(S, block, bits)}")
    if bits == 4:
        return _quantize4(master, rep, block, use_triton, out)
    q, s = out[:S].view(torch.int8), out[S:].view(torch.float32)
    if use_triton:
        nb = S // block
        _quant_k[(triton.cdiv(nb, ROWS),)](master, rep, q, s, nb, BLOCK=block, ROWS=ROWS)
        return out
    x = (master - rep.float()).view(-1, block)
    sc = x.abs().amax(1, keepdim=True) / 127
    q.copy_((x / sc.clamp_min(TINY)).round_().clamp_(-127, 127).view(-1))
    s.copy_(sc.view(-1))
    return out


def _quantize4(master, rep, block, use_triton, out):
    S = master.numel()
    if block % 2:
        raise ValueError(f"dz: bits 4 needs an even block, got {block}")
    s = out[S // 2:].view(torch.float32)
    if use_triton:
        nb = S // block
        _quant4_k[(triton.cdiv(nb, ROWS),)](master, rep, out, s, nb, BLOCK=block, ROWS=ROWS)
        return out
    x = (master - rep.float()).view(-1, block)
    amax = x.abs().amax(1, keepdim=True)
    sc = amax / amax.new_full((), 7.0)  # tensor divisor: CUDA divides a by a CPU scalar as a * (1/b), 1 ulp off div_rn
    q = ((x / sc.clamp_min(TINY)).round_().clamp_(-7, 7).to(torch.int32) & 15).view(-1, 2)
    out[:S // 2].copy_(q[:, 0] | (q[:, 1] << 4))
    s.copy_(sc.view(-1))
    return out


def _unpack4(b):
    """uint8 [..., n] -> int32 [..., 2n] (low nibble first, sign-extended)."""
    v = b.to(torch.int32)
    return torch.stack([((v & 15) ^ 8) - 8, (((v >> 4) & 15) ^ 8) - 8], -1).flatten(-2)


def dequantize(buf, S, block, bits=8):
    """uint8 [world, code_bytes + S/block*4] -> fp32 [world*S]."""
    if bits == 4:
        q = _unpack4(buf[:, :S // 2]).float().view(buf.shape[0], -1, block)
        return q.mul_(buf[:, S // 2:].view(torch.float32).view(buf.shape[0], -1, 1)).view(-1)
    q = buf[:, :S].view(torch.int8).float().view(buf.shape[0], -1, block)
    s = buf[:, S:].view(torch.float32).view(buf.shape[0], -1, 1)
    return q.mul_(s).view(-1)


def dequant_add(rep, buf, S, block, use_triton=False, bits=8):
    """rep[i] = cast(float(rep[i]) + q[i] * s[i // block]) in place, rep = [world*S] replica; buf may be a column
    slice of a wider (coalesced) [world, bytes] buffer."""
    if bits == 4:
        if use_triton:
            world, nb, st, c = buf.shape[0], S // block, buf.stride(0), S // 2
            _deq4_add_k[(triton.cdiv(world * nb, ROWS),)](rep, buf[:, :c], buf[:, c:].view(torch.float32), nb,
                                                          world * nb, st, st // 4, BLOCK=block, ROWS=ROWS)
        else:
            rep.copy_(dequantize(buf, S, block, bits=4).add_(rep))
        return
    if use_triton:
        world, nb, st = buf.shape[0], S // block, buf.stride(0)
        _deq_add_k[(triton.cdiv(world * nb, ROWS),)](rep, buf[:, :S].view(torch.int8),
                                                     buf[:, S:].view(torch.float32), nb, world * nb, st, st // 4,
                                                     BLOCK=block, ROWS=ROWS)
    else:
        rep.copy_(dequantize(buf, S, block).add_(rep))


class DZOptimizer:
    """AdamW over the master shards (hyperparameters as train.make_optimizer); step() also broadcasts the update.
    pipeline=True: one AdamW per unit, stepped in forward order, each unit's all-gather enqueued right after its update;
    False: one AdamW over everything, then the broadcast. Exposes param_groups (master shard views with .grad) for
    zero2.ShardScaler's unscale / inf check, which sees every grad before any update (deferred groups: through
    st.flag). Set .scaler (ShardScaler) when loss scaling is on and defer > 0: deferred grads are unscaled here."""

    def __init__(self, st, lr, impl="fused", pipeline=True):
        self.st, self.pipeline, self._scaler = st, pipeline, None
        if not pipeline and any(g.deferred or g.stale for g in st.groups):
            raise ValueError("dz: defer / stale need the pipelined optimizer step")
        cuda = st.cs is not None
        self.fused = impl == "fused" and cuda
        kw = {"fused": True} if self.fused else {"foreach": impl == "foreach" or cuda}

        def adamw(groups):
            ps = [(t, wd) for g in groups for t, _, wd in g.opt_params]
            pgs = [{"params": [t for t, w in ps if w == wd], "weight_decay": wd} for wd in (0.1, 0.0)]
            return torch.optim.AdamW([g for g in pgs if g["params"]], lr=lr, betas=(0.9, 0.95), **kw)

        self.opts = [adamw(u) for u in st.units] if pipeline else [adamw(st.groups)]
        self.param_groups = [pg for o in self.opts for pg in o.param_groups] + [{"params": [st.flag]}]

    @property
    def scaler(self):
        return self._scaler

    @scaler.setter
    def scaler(self, sc):  # dz also needs it in backward (stale grads are rescaled to the current loss scale)
        self._scaler = sc
        self.st.scaler = sc

    def step(self):
        if not self.pipeline:
            self.opts[0].step()
        st, dfr = self.st, [i for i, u in enumerate(self.st.units) if u[0].deferred]
        st.begin()
        for i, u in enumerate(st.units):
            if i in dfr:
                continue
            if self.pipeline:
                self.opts[i].step()
            st.send(u)
        if st._stale_pending:  # behind every all-gather on the (FIFO) comm stream: the next forward waits on those
            st.stale_rs()
        if dfr:
            sc = self.scaler
            inv = sc._scale.double().reciprocal().float() if sc is not None and sc.enabled else None
            st.deferred_step([st.units[i] for i in dfr], [self.opts[i] for i in dfr], inv)
        st.finish()

    def zero_grad(self, set_to_none=True):
        """Also starts the next gradient accumulation: the next backward overwrites the master grads."""
        if self.st._stale_pending:  # the scaler skipped step(): still refresh the stale grads
            self.st.stale_rs()
        for o in self.opts:
            o.zero_grad(set_to_none=set_to_none)
        for g in self.st.groups:
            g.acc = False


def wrap(model, bits="8", block=128, param_dtype=torch.float32, process_group=None, track=0, coalesce=1, check=0,
         defer=0, stale=0, root_alone=False, grad_bits=16, grad_sr=False):
    return DeltaZ(model, bits, block, param_dtype, process_group, track, coalesce, check, defer, stale, root_alone,
                  grad_bits, grad_sr)
