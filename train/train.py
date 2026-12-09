"""GPT DDP training loop with step timing.

    python -m torch.distributed.run --standalone --nproc_per_node 4 -m train.train \
        --model 124M --micro-batch 8 --precision fp16 --hook stock --out $SCR/stock.json

What one run does (rank 0 writes one JSON with env.meta.collect_meta() embedded):
  1. warmup steps (>= 3: DDP rebuilds its buckets after iteration 1, so the first 2 are always discarded),
  2. --windows timing windows of --window-steps steps each: per-step and per-window time from torch.cuda.Event pairs,
     synchronised and barrier-aligned between windows (never inside one); median + min/max over windows,
  3. optionally --trace-buckets N traced steps (train/bucket_trace.py; hook is wrapped for the whole run),
  4. optionally --profile-dir: torch.profiler over --profile-steps steps, one chrome trace per rank (big; keep on $SCR).

Comm hooks (--hook):
  stock     DDP's built-in C++ all-reduce (no Python hook). Default. Gradients are averaged in their dtype (fp32 here).
  stock-py  the same all-reduce as a Python hook (default_hooks.allreduce_hook); used when tracing, and the fair
            baseline for Python hooks.
  noop      returns the bucket unchanged in an already-completed Future: compute-only baseline. GRADIENTS ARE WRONG
            (not averaged); for timing only.
  pkg.mod:factory  plug-in entry point: factory(process_group, args) -> (state, hook), registered via
            ddp.register_comm_hook(state, hook). Extra flags go in --hook-arg k=v.
Model transforms (--model-transform pkg.mod:fn): fn(model, process_group, args) is called on the bare model before
DDP wrapping (e.g. reorder.tail_split:apply); options via --model-transform-arg k=v (args.model_transform_kv). The
returned handle, if any, gets handle.bind(ddp, tracer) after DDP is built, and handle.report() goes into the JSON.
Precision: fp16 = autocast(float16) + GradScaler, fp32 params/grads, so buckets are reduced in fp32. Turing has no bf16.
NCCL SM budget: --max-ctas / --min-ctas set ProcessGroupNCCL.Options().config on the default process group.
OOM: prints a grep-able 'PAIA_OOM' line and exits 3 (torchrun then stops the other ranks).
"""
import argparse
import contextlib
import datetime
import importlib
import inspect
import json
import math
import os
import statistics
import sys
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from train.bucket_trace import BucketTracer, sanity_problems
from train.data import make_data
from train.model import CONFIGS, GPT


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a = p.add_argument
    a("--model", default="124M", choices=sorted(CONFIGS))
    a("--micro-batch", type=int, default=8, help="sequences per rank per micro-step")
    a("--grad-accum", type=int, default=1, help="micro-steps per optimizer step (no_sync on all but the last)")
    a("--seq", type=int, default=None, help="tokens per sequence (default: model block_size)")
    a("--precision", default="fp16", choices=["fp16", "fp32"])
    a("--checkpoint", action="store_true", help="activation checkpointing per transformer block")
    a("--loss-chunk", type=int, default=0, help="training loss: LM head + cross-entropy per chunk of N tokens, "
      "checkpointed (no full logits tensor). 0 = off")
    a("--bucket-cap-mb", type=float, default=25.0)
    a("--grad-as-bucket-view", action="store_true", help="DDP gradient_as_bucket_view=True")
    a("--strategy", default="ddp", choices=["ddp", "zero2", "dz"],
      help="ddp = DDP all-reduce buckets; zero2 = train/zero2.py (per-block reduce-scatter in backward, sharded "
           "AdamW, all-gather prefetched into the next forward); dz = train/delta_z.py (zero2 backward/optimizer, "
           "persistent replicas, delta-compressed weight all-gather). zero2/dz ignore --hook/--bucket-cap-mb")
    a("--zero2-dtype", default="fp16", choices=["fp16", "fp32"], help="zero2: block all-gather / reduce-scatter dtype")
    a("--zero2-prefetch", type=int, default=2, help="zero2: blocks all-gathered ahead in forward (0 = FSDP2 default)")
    a("--zero2-reshard", action="store_true", help="zero2: free gathered weights after forward (FSDP2 default, ZeRO-3)")
    a("--zero2-sync-every", action="store_true", help="zero2 + grad-accum: reduce-scatter every micro-step (sharded "
      "grads, like dz) instead of keeping unsharded grads until the last micro-step (FSDP2 no_sync, more memory)")
    a("--dz-bits", default="8", choices=["8", "4", "16", "off"],
      help="dz: int8 delta | int4 delta | fp16 delta | full master")
    a("--dz-block", type=int, default=128, help="dz: elements per int8/int4 quantization scale")
    a("--dz-coalesce", type=int, default=1, help="dz: consecutive groups (root, blocks) per weight all-gather call")
    a("--dz-defer", type=int, default=0, help="dz: last K blocks reduce-scatter + update after the step, overlapping "
      "the next forward (exact)")
    a("--dz-stale", type=int, default=0, help="dz: first K units (root, h.0, ...) use 1-step stale reduced grads, so "
      "their reduce-scatter leaves the optimizer's critical path (not exact SGD for them; needs --grad-accum 1)")
    a("--dz-root-alone", action="store_true", help="dz: root (wte/wpe/ln_f) is its own all-gather unit; blocks are "
      "coalesced from h.0 on")
    a("--dz-grad-bits", type=int, default=16, choices=[16, 8], help="dz: gradient reduce-scatter as NCCL fp16 (16) or "
      "as a blockwise int8 all-to-all + dequantise-sum (8; approximate, no error feedback)")
    a("--dz-grad-sr", action="store_true", help="dz + --dz-grad-bits 8: stochastic rounding of the int8 gradient "
      "codes (unbiased; seeded per step / group / rank)")
    a("--dz-no-pipeline", action="store_true", help="dz: whole AdamW step first, then all gathers (A/B)")
    a("--optim", default="fused", choices=["fused", "foreach"], help="AdamW implementation")
    a("--hook", default="stock", help="stock | stock-py | noop | pkg.module:factory")
    a("--hook-arg", action="append", default=[], metavar="K=V", help="passed to a plug-in hook factory as args.hook_kv")
    a("--model-transform", default=None, metavar="PKG.MOD:FN", help="fn(model, process_group, args) before DDP")
    a("--model-transform-arg", action="append", default=[], metavar="K=V", help="-> args.model_transform_kv")
    a("--max-ctas", type=int, default=None, help="NCCL config max_ctas (default: NCCL's choice)")
    a("--min-ctas", type=int, default=None, help="NCCL config min_ctas (default: NCCL's choice)")
    a("--warmup", type=int, default=5, help="untimed steps first (forced >= 3)")
    a("--windows", type=int, default=5)
    a("--window-steps", type=int, default=10)
    a("--window-telemetry", action="store_true", help="read-only host/allocator snapshots at window boundaries")
    a("--trace-buckets", type=int, default=0, metavar="N", help="trace the bucket timeline for N steps after timing")
    a("--profile-dir", default=None, help="torch.profiler chrome traces go here (one per rank; large, keep on $SCR)")
    a("--profile-steps", type=int, default=3)
    a("--mem-snapshot", default=None, metavar="PATH", help="rank 0 records CUDA allocator history from model build "
      "through the warmup (phase labels init, s<k>/m<j>/fwd|bwd, s<k>/opt as user_metadata) and dumps it to PATH "
      "(pickle; keep on $SCR) before the timing windows, or at an OOM; analyse with bench/mem_peak.py")
    a("--data", default="synthetic", choices=["synthetic", "memmap", "fineweb"],
      help="fineweb = $PAIA_DATA_DIR/fineweb_edu_gpt2/train.bin (env/prepare_data.py)")
    a("--dist", default="uniform", choices=["uniform", "zipf"], help="synthetic token distribution")
    a("--data-path", default=None)
    a("--seed", type=int, default=1234)
    a("--lr", type=float, default=6e-4)
    a("--lr-warmup", type=int, default=0, help="linear LR warmup over the first N optimizer steps (0 = none)")
    a("--lr-decay", default="none", choices=["none", "cosine"], help="cosine: decay to --lr-min-ratio x lr at the "
      "last timed step (warmup + windows x window-steps); later steps (trace / profile) stay at the floor")
    a("--lr-min-ratio", type=float, default=0.1)
    a("--device", default="cuda", choices=["cuda", "cpu"], help="cpu = gloo, for tests")
    a("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "4")))
    a("--timeout-min", type=float, default=5.0, help="process-group timeout: a hung collective fails the run")
    a("--loss-log", action="store_true", help="record every step's loss (mean over ranks) in the JSON")
    a("--val-batches", type=int, default=0, help="after the run: mean loss over N micro-batches of val.bin per rank")
    a("--label", default="", help="free text copied into the JSON")
    a("--out", default=None, help="result JSON (rank 0)")
    args = p.parse_args(argv)
    args.warmup = max(args.warmup, 3)
    if args.strategy == "dz" and args.dz_stale and args.grad_accum > 1:
        raise ValueError("--dz-stale needs --grad-accum 1")
    if args.strategy == "dz" and args.dz_defer and args.grad_accum > 1:
        raise ValueError("--dz-defer needs --grad-accum 1 (deferred groups keep one backward's local grads)")
    args.hook_kv = dict(kv.split("=", 1) for kv in args.hook_arg)
    args.model_transform_kv = dict(kv.split("=", 1) for kv in args.model_transform_arg)
    return args


# -- process group ------------------------------------------------------------------------------
def nccl_options(max_ctas, min_ctas):
    if max_ctas is None and min_ctas is None:
        return None
    opts = dist.ProcessGroupNCCL.Options()
    if min_ctas is not None and max_ctas is None:
        max_ctas = max(32, min_ctas)  # NCCL rejects min_ctas without a max
    if max_ctas is not None:
        opts.config.max_ctas = max_ctas
    if min_ctas is not None:
        opts.config.min_ctas = min_ctas
    return opts


def init_dist(args):
    """Initialise the default process group from torchrun's env (no-op if the caller already did, e.g. tests)."""
    if args.device == "cuda":
        if not torch.cuda.is_available():
            sys.exit("train.py: --device cuda but CUDA is not available")
        local = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
    else:
        device = torch.device("cpu")
    if not dist.is_initialized():
        kw = {"timeout": datetime.timedelta(minutes=args.timeout_min)}
        if args.device == "cuda":
            kw["device_id"] = device
            opts = nccl_options(args.max_ctas, args.min_ctas)
            if opts is not None:
                # the kwarg was renamed in some torch versions; accept either
                name = "pg_options" if "pg_options" in inspect.signature(dist.init_process_group).parameters \
                    else "backend_options"
                kw[name] = opts
        dist.init_process_group("nccl" if args.device == "cuda" else "gloo", **kw)
    elif args.max_ctas is not None or args.min_ctas is not None:
        raise RuntimeError("--max-ctas/--min-ctas need train.py to create the process group itself")
    return device


# -- model / DDP / hooks ------------------------------------------------------------------------
def build_ddp(model, device, bucket_cap_mb=25.0, grad_as_bucket_view=False, process_group=None):
    return DDP(model, device_ids=[device.index] if device.type == "cuda" else None,
               bucket_cap_mb=bucket_cap_mb, gradient_as_bucket_view=grad_as_bucket_view,
               process_group=process_group)


def resolve_hook(spec, process_group, args=None):
    """Return (state, hook) for a --hook spec, or None for DDP's built-in all-reduce."""
    from torch.distributed.algorithms.ddp_comm_hooks import debugging_hooks, default_hooks
    if spec == "stock":
        return None
    if spec == "stock-py":
        return process_group, default_hooks.allreduce_hook  # divide by world size, then all-reduce (= built-in)
    if spec == "noop":
        return None, debugging_hooks.noop_hook
    if ":" in spec:
        mod, fn = spec.split(":", 1)
        return getattr(importlib.import_module(mod), fn)(process_group, args)
    raise ValueError(f"unknown --hook {spec!r} (stock | stock-py | noop | pkg.module:factory)")


def install_hook(ddp, spec, process_group=None, tracer=None, args=None):
    """Register the comm hook; with a tracer, wrap it (stock becomes stock-py). Returns the effective hook name."""
    sh = resolve_hook(spec, process_group, args)
    if tracer is not None and sh is None:
        sh, spec = resolve_hook("stock-py", process_group, args), "stock-py"
    if sh is not None:
        state, hook = tracer.wrap(*sh) if tracer is not None else sh
        ddp.register_comm_hook(state, hook)
    return spec


def apply_model_transform(spec, model, process_group, args):
    """--model-transform pkg.mod:fn -> fn(model, process_group, args) (returns a handle or None)."""
    if not spec:
        return None
    mod, fn = spec.split(":", 1)
    return getattr(importlib.import_module(mod), fn)(model, process_group, args)


def lr_factor(t, warmup, decay, total, min_ratio):
    """LR multiplier for optimizer step t (0-based): linear warmup (t+1)/warmup over the first `warmup` steps, then
    constant (decay none) or cosine from 1 down to min_ratio at step total - 1 (clamped there afterwards)."""
    if warmup and t < warmup:
        return (t + 1) / warmup
    if decay == "cosine":
        span = max(total - 1 - warmup, 1)
        x = min(max(t - warmup, 0) / span, 1.0)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * x))
    return 1.0


def make_optimizer(model, lr, device, impl="fused"):
    """AdamW; impl 'fused' (one CUDA kernel, default) or 'foreach' (multi-tensor ops; fallback for zero2's DTensor
    shards if the fused kernel misbehaves on them). Returns (optimizer, fused)."""
    # zero2 + tail_split: the tied weight stays a plain replicated tensor next to DTensor shards. foreach/fused AdamW
    # batch per param group and refuse mixed torch.Tensor/DTensor lists, so split groups by kind too.
    try:
        from torch.distributed.tensor import DTensor
    except ImportError:  # pragma: no cover
        DTensor = ()
    groups = []
    for wd, sel in ((0.1, lambda p: p.dim() >= 2), (0.0, lambda p: p.dim() < 2)):
        for is_dt in (True, False):
            ps = [p for p in model.parameters() if sel(p) and isinstance(p, DTensor) == is_dt]
            if ps:
                groups.append({"params": ps, "weight_decay": wd})
    fused = impl == "fused" and device.type == "cuda" and "fused" in inspect.signature(torch.optim.AdamW).parameters
    kw = {"fused": True} if fused else {"foreach": impl == "foreach" or device.type == "cuda"}
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), **kw), fused


# -- timing helpers -----------------------------------------------------------------------------
class Clock:
    """CUDA events on GPU (async, read after a sync), perf_counter on CPU."""

    def __init__(self, cuda):
        self.cuda = cuda

    def mark(self):
        if self.cuda:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            return ev
        return time.perf_counter()

    def ms(self, a, b):
        return a.elapsed_time(b) if self.cuda else (b - a) * 1e3

    def sync(self):
        if self.cuda:
            torch.cuda.synchronize()


def spread(xs):
    return {"median": statistics.median(xs), "min": min(xs), "max": max(xs), "n": len(xs)}


# -- the run ------------------------------------------------------------------------------------
def run(args):
    device = init_dist(args)
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)  # identical init on every rank (DDP also broadcasts rank 0's weights)
    cfg = CONFIGS[args.model]
    seq = args.seq or cfg.block_size
    cuda = device.type == "cuda"
    fp16 = args.precision == "fp16"
    if fp16 and not cuda:
        raise ValueError("--precision fp16 needs --device cuda")

    # --mem-snapshot: rank 0 records allocator history from here (model, replicas, optimizer state get their frames)
    # to the end of the warmup; every event carries the phase label set last (bench/mem_peak.py)
    mem_rec = [bool(args.mem_snapshot) and cuda and rank == 0]
    if mem_rec[0]:
        torch.cuda.memory._record_memory_history(max_entries=200000, stacks="python")  # python frames: fast dump
        torch.cuda.memory._set_memory_metadata("init")
    model = GPT(cfg, checkpoint=args.checkpoint, loss_chunk=args.loss_chunk).to(device)
    transform = apply_model_transform(args.model_transform, model, dist.group.WORLD, args)
    zero2, dz = args.strategy == "zero2", args.strategy == "dz"
    sync_flag = dzs = None
    if (zero2 or dz) and args.trace_buckets:
        raise ValueError(f"--strategy {args.strategy} has no bucket tracer (--trace-buckets)")
    if (zero2 or dz) and args.hook != "stock":
        raise ValueError(f"--strategy {args.strategy} replaces DDP comm hooks; leave --hook stock")
    if dz:
        if transform is not None:
            raise ValueError("--strategy dz does not support --model-transform")
        from train import delta_z
        dzs = delta_z.wrap(model, bits=args.dz_bits, block=args.dz_block,
                           param_dtype=torch.float16 if fp16 else torch.float32,
                           track=50 if os.environ.get("PAIA_DZ_TRACK") == "1" else 0,  # rank 0 prints every 50
                           coalesce=args.dz_coalesce, defer=args.dz_defer, stale=args.dz_stale,
                           root_alone=args.dz_root_alone, grad_bits=args.dz_grad_bits, grad_sr=args.dz_grad_sr,
                           check=int(os.environ.get("PAIA_DZ_CHECK", "0")))  # replica checksums across ranks
        ddp, tracer = model, None
        if dzs.grad_bits == 8 and not args.lr_warmup and rank == 0:
            print("[train] warning: --dz-grad-bits 8 without --lr-warmup: at constant lr int8 gradients can tip early "
                  "instabilities into loss spikes; tested safe with --lr-warmup 150 --lr-decay cosine",
                  flush=True)
        hook_used = (f"dz ({args.dz_bits} delta all-gather, block {args.dz_block}, coalesce {args.dz_coalesce}, "
                     f"defer {args.dz_defer}, stale {args.dz_stale}, grad {dzs.grad_bits}-bit"
                     f"{' stochastic-rounded' if dzs.grad_sr else ''}, "
                     f"{'PAIA_DZ_NOSYNC=' + dzs.nosync + ', ' if dzs.nosync and dzs.nosync != 'a2a8' else ''}"
                     f"{'one-shot' if args.dz_no_pipeline else 'per-group pipelined'} AdamW, "
                     f"{'fp16' if fp16 else 'fp32'} replicas / reduce-scatter)")
    elif zero2:
        if args.zero2_dtype == "fp16" and not fp16:
            raise ValueError("--zero2-dtype fp16 gathers fp16 weights, which needs --precision fp16 (autocast)")
        from train import zero2 as z2
        ignored = {transform.weight} if transform is not None and hasattr(transform, "weight") else None
        ddp = z2.wrap(model, comm_dtype=args.zero2_dtype, prefetch=args.zero2_prefetch, ignored=ignored,
                       reshard=args.zero2_reshard)
        tracer = None
        sync_flag = z2.SyncFlag()
        if transform is not None and hasattr(transform, "bind"):
            transform.bind(sync_flag, None)
        hook_used = (f"zero2 ({args.zero2_dtype} reduce-scatter / all-gather, prefetch {args.zero2_prefetch}"
                     f"{', reshard after forward (ZeRO-3)' if args.zero2_reshard else ''}"
                     f"{', reduce-scatter every micro-step' if args.zero2_sync_every and args.grad_accum > 1 else ''})")
    else:
        ddp = build_ddp(model, device, args.bucket_cap_mb, args.grad_as_bucket_view)
        tracer = BucketTracer(model, device) if args.trace_buckets else None
        if transform is not None and hasattr(transform, "bind"):
            transform.bind(ddp, tracer)
        hook_used = install_hook(ddp, args.hook, dist.group.WORLD, tracer, args)
    if dz:
        opt = dzs.optimizer(args.lr, args.optim, pipeline=not args.dz_no_pipeline)
        fused = opt.fused
    else:
        opt, fused = make_optimizer(model, args.lr, device, args.optim)
    if zero2 or dz:
        from train import zero2 as z2
        scaler = z2.ShardScaler(device, enabled=fp16)
        if dz:
            opt.scaler = scaler  # deferred groups are unscaled by dz with the scale their backward used
    else:
        scaler = torch.amp.GradScaler("cuda", enabled=fp16)
    autocast = (lambda: torch.autocast("cuda", dtype=torch.float16)) if fp16 else contextlib.nullcontext
    data = make_data(args.data, args.micro_batch, seq, cfg.vocab_size, device, seed=args.seed + rank,
                     dist=args.dist, path=args.data_path)
    clock = Clock(cuda)
    last_loss = []
    loss_log = []  # GPU scalars, reduced once at the end: no per-step sync
    skipped = torch.zeros((), device=device)  # GradScaler skipped steps (scale went down), counted on GPU: no sync

    n_opt = [0]  # optimizer steps so far (LR schedule)
    lr_total = args.warmup + args.windows * args.window_steps

    def mem_phase(label):
        if mem_rec[0]:
            torch.cuda.memory._set_memory_metadata(f"s{n_opt[0] - 1}/{label}")

    def step():
        if args.lr_warmup or args.lr_decay != "none":
            f = lr_factor(n_opt[0], args.lr_warmup, args.lr_decay, lr_total, args.lr_min_ratio)
            for pg in opt.param_groups:
                if "lr" in pg:
                    pg["lr"] = args.lr * f
        n_opt[0] += 1
        for m in range(args.grad_accum):
            mem_phase(f"m{m}/fwd")
            x, y = data.next()
            last = m == args.grad_accum - 1
            if zero2:  # FSDP2's no_sync: accumulate unreduced grads locally on all but the last micro-step
                sync = last or args.zero2_sync_every  # --zero2-sync-every: reduce-scatter each micro-step instead
                if args.grad_accum > 1:
                    ddp.set_requires_gradient_sync(sync)
                sync_flag.require_backward_grad_sync = sync
                sync_ctx = contextlib.nullcontext()
            elif dz:  # reduce-scatter every micro-step, accumulate into the fp32 master grads (zero_grad resets)
                sync_ctx = contextlib.nullcontext()
            else:
                sync_ctx = ddp.no_sync() if not last else contextlib.nullcontext()
            with sync_ctx:
                with autocast():
                    # keep only the loss: binding the logits (mb x seq x vocab fp32, 1.5 GB at 124M mb=8) kept them
                    # alive into the next micro-step's forward and OOM'd grad-accum 2
                    loss = ddp(x, y)[1]
                mem_phase(f"m{m}/bwd")
                scaler.scale(loss / args.grad_accum).backward()
        mem_phase("opt")
        scaler.step(opt)
        prev = scaler._scale.clone() if fp16 else None
        scaler.update()
        if fp16:
            skipped.add_((scaler._scale < prev).float())
        opt.zero_grad(set_to_none=True)
        last_loss[:] = [loss.detach()]
        if args.loss_log:
            loss_log.append(loss.detach().float())

    def barrier():
        clock.sync()
        dist.barrier()

    # 1. warmup (includes DDP's bucket rebuild after iteration 1)
    if mem_rec[0]:
        torch.cuda.memory._set_memory_metadata("warmup")
    for _ in range(args.warmup):
        step()
    barrier()
    if mem_rec[0]:
        torch.cuda.memory._set_memory_metadata("end")
        os.makedirs(os.path.dirname(os.path.abspath(args.mem_snapshot)), exist_ok=True)
        torch.cuda.memory._dump_snapshot(args.mem_snapshot)
        torch.cuda.memory._record_memory_history(enabled=None)
        torch.cuda.memory._set_memory_metadata("")
        mem_rec[0] = False
        print(f"[train] mem snapshot (warmup steps 0..{args.warmup - 1}) -> {args.mem_snapshot}", flush=True)

    # 2. timing windows
    win_ms, step_ms, window_telemetry = [], [], []
    for window in range(args.windows):
        barrier()
        if args.window_telemetry:
            from train.window_telemetry import snapshot
            before = snapshot(device)
            wall_start = time.perf_counter()
        marks = [clock.mark()]
        for _ in range(args.window_steps):
            step()
            marks.append(clock.mark())
        clock.sync()
        if args.window_telemetry:
            wall_ms = (time.perf_counter() - wall_start) * 1e3 / args.window_steps
            after = snapshot(device)
            window_telemetry.append({"window": window, "first_step": args.warmup + window * args.window_steps,
                                     "steps": args.window_steps, "host_ms_per_step": wall_ms,
                                     "before": before, "after": after})
        per = [clock.ms(marks[i], marks[i + 1]) for i in range(args.window_steps)]
        step_ms.append(per)
        win_ms.append(clock.ms(marks[0], marks[-1]) / args.window_steps)
        if args.window_telemetry and rank == 0:
            print(f"[window] {args.label} w={window} cuda_ms={win_ms[-1]:.3f} host_ms={wall_ms:.3f}", flush=True)

    # 3. bucket timeline
    timeline, problems = [], []
    if tracer:
        barrier()
        for _ in range(args.trace_buckets):
            tracer.begin_step()
            step()
            row = tracer.end_step()
            problems += sanity_problems(row)
            timeline.append(row)

    # 4. torch.profiler (chrome trace per rank)
    trace_file = None
    if args.profile_dir:
        from torch.profiler import ProfilerActivity, profile, schedule
        os.makedirs(args.profile_dir, exist_ok=True)
        trace_file = os.path.join(args.profile_dir, f"rank{rank}.pt.trace.json")
        acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if cuda else [])
        barrier()
        with profile(activities=acts, schedule=schedule(wait=0, warmup=1, active=args.profile_steps),
                     on_trace_ready=lambda p: p.export_chrome_trace(trace_file)) as prof:
            for _ in range(1 + args.profile_steps):
                step()
                prof.step()
        barrier()

    loss_curve = None
    if loss_log:
        t = torch.stack(loss_log)
        dist.all_reduce(t)
        loss_curve = (t / world).tolist()
    val_loss = None
    if dz:
        dzs.flush()  # deferred updates land before validation / the final numbers
    if args.val_batches:
        vpath = os.path.join(os.path.dirname(data.path), "val.bin") if args.data != "synthetic" else None
        vdata = make_data(args.data, args.micro_batch, seq, cfg.vocab_size, device, seed=999 + rank,
                          dist=args.dist, path=vpath)
        model.eval()
        acc = torch.zeros((), device=device)
        with torch.no_grad():
            for _ in range(args.val_batches):
                x, y = vdata.next()
                with autocast():
                    acc += model(x, y)[1].float()
        model.train()
        dist.all_reduce(acc)
        val_loss = float(acc / (world * args.val_batches))

    clock.sync()
    mine = {
        "rank": rank, "window_ms": win_ms, "step_ms": step_ms, "loss_last": float(last_loss[0]),
        "window_telemetry": window_telemetry,
        "max_mem_alloc_gb": torch.cuda.max_memory_allocated(device) / 2**30 if cuda else None,
        "max_mem_reserved_gb": torch.cuda.max_memory_reserved(device) / 2**30 if cuda else None,
        "timeline": timeline, "timeline_problems": problems, "profiler_trace": trace_file,
    }
    ranks = [None] * world
    dist.all_gather_object(ranks, mine)
    if rank != 0:
        return None

    # slowest rank per window: all ranks are coupled by the all-reduce, this is what training sees
    win_max = [max(r["window_ms"][w] for r in ranks) for w in range(args.windows)]
    from env.meta import collect_meta
    result = {
        "kind": "train_run",
        "status": "ok",
        "meta": collect_meta(),
        "config": {k: v for k, v in vars(args).items()},
        "derived": {
            "world": world, "seq": seq, "n_params": model.num_params(),
            "grad_bytes": sum(p.numel() * 4 for p in model.parameters()),
            "tokens_per_step": world * args.micro_batch * args.grad_accum * seq,
            "hook_used": hook_used, "tracer_installed": tracer is not None,
            "grad_scaler": {"final_scale": scaler.get_scale(), "skipped_steps": int(skipped.item())} if fp16 else None,
            "strategy": args.strategy,
            "grad_reduce_dtype": (f"{args.zero2_dtype} (zero2 reduce-scatter)" if zero2 else
                                  ("int8 blockwise all-to-all (dz --dz-grad-bits 8)" if dzs.grad_bits == 8 else
                                   f"{'fp16' if fp16 else 'fp32'} (dz reduce-scatter)") if dz else
                                  "fp16 (fp16_compress hook)" if args.hook.endswith(":fp16") else "fp32"),
            "compute_dtype": "fp16 autocast" if fp16 else "fp32",
            "optimizer": f"AdamW fused={fused}", "data": f"{args.data} ({args.dist})" if args.data == "synthetic"
            else f"{args.data} ({data.path}, {len(data.data)} tokens)",
            "data_meta": None if args.data == "synthetic" or data.meta is None else
            {k: data.meta.get(k) for k in ("source", "config", "splits", "tokenizer", "date", "script_commit")},
            "gpu_total_gb": torch.cuda.get_device_properties(device).total_memory / 2**30 if cuda else None,
            "nccl_max_ctas": args.max_ctas, "nccl_min_ctas": args.min_ctas,
            "dz": dzs.report() if dz else None,
        },
        "loss_curve": loss_curve, "val_loss": val_loss,
        "step_ms": spread(win_max),
        "step_ms_rank0": spread(ranks[0]["window_ms"]),
        "ranks": [{k: v for k, v in r.items() if k != "timeline"} for r in ranks],
        "timeline_rank0": ranks[0]["timeline"],
        "timeline_problems": sorted({p for r in ranks for p in r["timeline_problems"]}),
        "profiler_traces": [r["profiler_trace"] for r in ranks if r["profiler_trace"]],
        "model_transform": args.model_transform, "model_transform_kv": args.model_transform_kv,
        "model_transform_report": transform.report() if hasattr(transform, "report") else None,
    }
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(result, f, indent=1)
    s = result["step_ms"]
    print(f"[train] {args.model} mb={args.micro_batch} accum={args.grad_accum} hook={hook_used} bucket={args.bucket_cap_mb}MB "
          f"max_ctas={args.max_ctas} transform={args.model_transform}{args.model_transform_kv or ''} step {s['median']:.1f} ms [{s['min']:.1f}, {s['max']:.1f}] "
          f"mem {mine['max_mem_reserved_gb']} GB loss {mine['loss_last']:.3f}", flush=True)
    return result


def main(argv=None):
    args = parse_args(argv)
    try:
        run(args)
    except torch.OutOfMemoryError as e:
        rank = os.environ.get("RANK", "?")
        peak = torch.cuda.max_memory_reserved() / 2**30 if torch.cuda.is_available() else -1
        if args.mem_snapshot and rank in ("0", "?") and torch.cuda.is_available() \
                and not os.path.exists(args.mem_snapshot):  # an OOM after the warmup dump keeps that snapshot
            with contextlib.suppress(Exception):  # OOM inside the recorded warmup: keep the history up to it
                os.makedirs(os.path.dirname(os.path.abspath(args.mem_snapshot)), exist_ok=True)
                torch.cuda.memory._dump_snapshot(args.mem_snapshot)
                print(f"[train] mem snapshot at OOM -> {args.mem_snapshot}", flush=True)
        print(f"PAIA_OOM rank={rank} model={args.model} micro_batch={args.micro_batch} "
              f"peak_reserved_gb={peak:.2f} :: {str(e).splitlines()[0]}", flush=True)
        os._exit(3)  # no clean shutdown: peers may be blocked in a collective; torchrun tears them down
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
