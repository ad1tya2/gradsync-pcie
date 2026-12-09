"""ZeRO-2-style sharded data parallelism for the GPT harness (split optimizer state
across GPUs and overlap the weight gathering with the next forward).

    model = GPT(cfg).to(dev)
    net = zero2.wrap(model, comm_dtype="fp16", prefetch=2, ignored={tied_weight} or None)
    opt = AdamW(net.parameters())           # create AFTER wrap: parameters are now DTensor shards
    scaler = zero2.ShardScaler(dev)          # GradScaler whose inf check is all-reduced over the shards

Why: at 350M mb 2 the link is the bottleneck. DDP all-reduces every bucket during backward
(2(N-1)/N x S per GPU each way), so the whole gradient volume competes with backward compute. Here each transformer block is one FSDP2 unit:
  backward  : per block, reduce-scatter of its gradient ((N-1)/N x S: half the bytes of an all-reduce) as soon as
              the block's backward is done; each rank keeps only its 1/N shard of the gradient.
  optimizer : AdamW on the local 1/N shard only (1/N of the optimizer time and state memory).
  forward   : per block, all-gather of the updated fp16 weights, prefetched `prefetch` blocks ahead, so it overlaps
              the next forward's compute: the second half of the traffic moves out of backward into the forward,
              where the PCIe links are otherwise idle.
reshard_after_forward=False keeps the gathered weights through backward (no backward all-gather: ZeRO-2, not
ZeRO-3); they are freed after backward.

Precision (matches the DDP fp16 runs as closely as possible): fp32 master shards, blocks gathered and reduced in
`comm_dtype` (fp16 = like fp16_compress_hook, fp32 = exact). Blocks keep cast_forward_inputs=False so the residual
stream stays fp32 as in the DDP model; torch.autocast still runs matmuls in fp16 and layer_norm in fp32. The root
unit (wte/wpe/ln_f, tied lm_head) is gathered in fp32 so the embedding output is fp32 as in DDP; its gradient is
reduced in comm_dtype.

`ignored`: parameters FSDP must leave alone (replicated, full optimizer step on every rank). Used for the tied
embedding when reorder/tail_split.py handles its gradient (early head all-reduce + late lookup all-gather).
"""
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor

COMM_DTYPES = {"fp16": torch.float16, "fp32": None}


def wrap(model, comm_dtype="fp16", prefetch=2, ignored=None, process_group=None, reshard=False):
    """Shard `model` in place (one FSDP2 unit per transformer block + the root) and return it.
    reshard=True frees the gathered block weights after forward and re-gathers them in backward (FSDP2's default,
    ZeRO-3): less memory, more all-gather traffic. Used as the stock-FSDP baseline at 774M."""
    if comm_dtype not in COMM_DTYPES:
        raise ValueError(f"zero2: comm_dtype {comm_dtype!r} not in {sorted(COMM_DTYPES)}")
    dt = COMM_DTYPES[comm_dtype]
    pg = process_group if process_group is not None else dist.group.WORLD
    dev_type = next(model.parameters()).device.type
    # the default process group itself, so its NCCL options (min/max CTAs) and stream priority apply
    mesh = DeviceMesh.from_group(pg, dev_type)
    blocks = list(model.transformer.h)
    mp_block = MixedPrecisionPolicy(param_dtype=dt, reduce_dtype=dt, cast_forward_inputs=False)
    for b in blocks:
        fully_shard(b, mesh=mesh, reshard_after_forward=reshard, mp_policy=mp_block)
    mp_root = MixedPrecisionPolicy(param_dtype=None, reduce_dtype=dt, cast_forward_inputs=False)
    fully_shard(model, mesh=mesh, reshard_after_forward=reshard, mp_policy=mp_root,
                ignored_params=set(ignored) if ignored else None)
    if prefetch > 0:
        model.set_modules_to_forward_prefetch(blocks[:prefetch])
        for i, b in enumerate(blocks):
            nxt = blocks[i + 1:i + 1 + prefetch]
            if nxt:
                b.set_modules_to_forward_prefetch(nxt)
    return model


def local(t):
    return t.to_local() if isinstance(t, DTensor) else t


def full_grads(model):
    """{name: full gradient} (all-gathers DTensor shards; collective, call on every rank)."""
    out = {}
    for n, p in model.named_parameters():
        if p.grad is None:
            continue
        g = p.grad
        out[n] = (g.full_tensor() if isinstance(g, DTensor) else g).detach().clone()
    return out


def full_params(model):
    return {n: (p.full_tensor() if isinstance(p, DTensor) else p).detach().clone()
            for n, p in model.named_parameters()}


class ShardScaler:
    """Dynamic loss scaling for sharded gradients (same defaults and update rule as torch.amp.GradScaler).

    Every rank holds a different gradient shard, so the "found inf" flag is all-reduced (MAX) before deciding to step:
    otherwise ranks could disagree and their shards would drift. Exposes `_scale` and get_scale() like GradScaler
    (train.py counts skipped steps from `_scale`).
    """

    def __init__(self, device, enabled=True, init_scale=2.0 ** 16, growth_factor=2.0, backoff_factor=0.5,
                 growth_interval=2000, process_group=None):
        self.enabled = enabled
        self.pg = process_group
        self.gf, self.bf, self.gi = growth_factor, backoff_factor, growth_interval
        self._scale = torch.full((), init_scale, dtype=torch.float32, device=device)
        self._growth = torch.zeros((), dtype=torch.int32, device=device)
        self._found = torch.zeros(1, dtype=torch.float32, device=device)

    def scale(self, loss):
        return loss * self._scale.to(loss.dtype) if self.enabled else loss

    def step(self, opt):
        if not self.enabled:
            opt.step()
            return True
        inv = self._scale.double().reciprocal().float().reshape(1)
        self._found.zero_()
        by_dtype = {}
        for group in opt.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    g = local(p.grad)
                    by_dtype.setdefault(g.dtype, []).append(g)
        for gs in by_dtype.values():
            torch._amp_foreach_non_finite_check_and_unscale_(gs, self._found, inv)
        dist.all_reduce(self._found, op=dist.ReduceOp.MAX, group=self.pg)
        if self._found.item() == 0.0:  # one host sync per step, as GradScaler does
            opt.step()
            return True
        return False

    def update(self):
        if self.enabled:
            torch._amp_update_scale_(self._scale, self._growth, self._found, self.gf, self.bf, self.gi)

    def get_scale(self):
        return self._scale.item() if self.enabled else 1.0


class SyncFlag:
    """Stand-in for DDP's require_backward_grad_sync, so reorder/tail_split.py sees gradient accumulation."""
    require_backward_grad_sync = True
