"""Our GPT under DeepSpeed ZeRO-3 / ZeRO++ / ZeRO-2, timed exactly like train/train.py (for the dz comparison).

    torchrun --standalone --nproc_per_node=4 -m train.ds_zeropp --model 774M --micro-batch 2 \
        --ds-config z3_qw --data fineweb --out $SCR/774M_z3_qw.json

--ds-config (the DeepSpeed config dict is built in code, see ds_config(); it is stored in the JSON):
  z3       ZeRO-3, fp16 (dynamic loss scale), overlap_comm, contiguous gradients, fp16 reduce-scatter,
           prefetch ~2 transformer blocks, reduce bucket ~2.5 blocks (override with --reduce-bucket/--prefetch-bucket)
  z3_qw    z3 + zero_quantized_weights        (ZeRO++ qwZ: int8 block-quantized weight all-gather)
  z3_qwqg  z3_qw + zero_quantized_gradients   (ZeRO++ qgZ: int4 all-to-all gradient reduce-scatter). NOTE: DeepSpeed
           (0.20.2 stage3.py: `if all2all_process_group is not None and num_nodes > 1`) uses qgZ only across nodes,
           num_nodes = world / device_count(); on one 4-GPU node it silently falls back to the plain fp16
           reduce-scatter, i.e. z3_qwqg == z3_qw. --qgz-fake-nodes makes DeepSpeed's accelerator report 1 device
           per node, so each GPU is its own "node" and the int4 all-to-all runs across the 4 GPUs.
  z3_hpz   z3 + zero_hpz_partition_size=--hpz-size (ZeRO++ hpZ; size 4 on one 4-GPU node = a full secondary copy)
  z2       DeepSpeed's own ZeRO-2 (fp16 reduce-scatter, sharded optimizer), for reference
The quantized configs JIT-build DeepSpeed's quantizer extension on first use (nvcc + ninja, into
$TORCH_EXTENSIONS_DIR; the sbatch points that at node scratch and prebuilds once before the torchrun ranks start).

Precision: DeepSpeed's fp16 mode, NOT train.py's autocast: the module is cast to fp16 (.half()), fp32 master weights
live in the ZeRO optimizer partitions, dynamic loss scaling is DeepSpeed's (init 2^16). The model's cross-entropy runs
on fp32 logits (model.py), LayerNorm runs in fp16. No bf16 (Turing).
Optimizer: torch.optim.AdamW(fused=True) as a client optimizer (train.train.make_optimizer: lr, betas (0.9, 0.95),
weight decay 0.1 on >=2-D params, 0 otherwise), so DeepSpeed's FusedAdam (a CUDA JIT build) is never needed.
No gradient clipping and a constant lr, as in train.py.
Timing: warmup steps, then --windows windows of --window-steps optimizer steps (each = --grad-accum micro-steps of
engine forward/backward/step), CUDA events, barrier-aligned between windows; slowest rank per window, median over
windows. JSON schema follows train.py (kind train_run, step_ms, ranks, derived, meta) plus derived.deepspeed.
OOM: prints a grep-able 'PAIA_OOM' line and exits 3.
"""
import argparse
import json
import os
import sys
import types

import torch
import torch.distributed as dist

from train.data import make_data
from train.model import CONFIGS, GPT
from train.train import Clock, init_dist, make_optimizer, spread

DS_CONFIGS = ("z3", "z3_qw", "z3_qwqg", "z3_hpz", "z2")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a = p.add_argument
    a("--model", default="124M", choices=sorted(CONFIGS))
    a("--ds-config", default="z3", choices=DS_CONFIGS)
    a("--micro-batch", type=int, default=8, help="sequences per rank per micro-step")
    a("--grad-accum", type=int, default=1, help="DeepSpeed gradient_accumulation_steps")
    a("--seq", type=int, default=None, help="tokens per sequence (default: model block_size)")
    a("--checkpoint", action="store_true", help="activation checkpointing per transformer block (model.py)")
    a("--reduce-bucket", type=float, default=None, help="reduce_bucket_size in elements (default 2.5 blocks)")
    a("--prefetch-bucket", type=float, default=None, help="z3 stage3_prefetch_bucket_size (default 2 blocks)")
    a("--persist-threshold", type=float, default=1e5, help="z3 stage3_param_persistence_threshold (DS default)")
    a("--hpz-size", type=int, default=4, help="z3_hpz: zero_hpz_partition_size")
    a("--qgz-fake-nodes", action="store_true", help="z3_qwqg: DeepSpeed sees 1 GPU per node, so qgZ really runs on "
      "one node (otherwise it falls back to reduce-scatter there)")
    a("--warmup", type=int, default=5, help="untimed steps first (forced >= 3)")
    a("--windows", type=int, default=5)
    a("--window-steps", type=int, default=10)
    a("--data", default="synthetic", choices=["synthetic", "memmap", "fineweb"])
    a("--dist", default="uniform", choices=["uniform", "zipf"], help="synthetic token distribution")
    a("--data-path", default=None)
    a("--seed", type=int, default=1234)
    a("--lr", type=float, default=6e-4)
    a("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "4")))
    a("--timeout-min", type=float, default=10.0, help="process-group timeout (a hung collective fails the run)")
    a("--loss-log", action="store_true", help="record every step's loss (mean over ranks) in the JSON")
    a("--val-batches", type=int, default=0, help="after the run: mean loss over N micro-batches of val.bin per rank")
    a("--label", default="", help="free text copied into the JSON")
    a("--out", default=None, help="result JSON (rank 0)")
    args = p.parse_args(argv)
    args.warmup = max(args.warmup, 3)
    if args.qgz_fake_nodes and args.ds_config != "z3_qwqg":
        p.error("--qgz-fake-nodes only applies to --ds-config z3_qwqg")
    return args


def block_numel(cfg):
    """Parameters of one transformer block (attn qkv + proj, MLP 4x, 2 LayerNorms, biases)."""
    h = cfg.n_embd
    return 12 * h * h + 13 * h


def ds_config(name, micro_batch, grad_accum, world, cfg, reduce_bucket=None, prefetch_bucket=None,
              persist_threshold=1e5, hpz_size=4):
    """The DeepSpeed config dict for --ds-config `name` (pure function, no DeepSpeed import)."""
    if name not in DS_CONFIGS:
        raise ValueError(f"unknown --ds-config {name!r} ({' | '.join(DS_CONFIGS)})")
    blk = block_numel(cfg)
    reduce_bucket = int(reduce_bucket or 2.5 * blk)
    zero = {
        "stage": 2 if name == "z2" else 3,
        "overlap_comm": True,
        "contiguous_gradients": True,
        "reduce_scatter": True,
        "reduce_bucket_size": reduce_bucket,
    }
    if name == "z2":
        zero.update({"allgather_partitions": True, "allgather_bucket_size": reduce_bucket})
    else:
        zero.update({
            "stage3_prefetch_bucket_size": int(prefetch_bucket or 2 * blk),
            "stage3_param_persistence_threshold": int(persist_threshold),
            "stage3_max_live_parameters": int(1e9),
            "stage3_max_reuse_distance": int(1e9),
        })
    if name in ("z3_qw", "z3_qwqg"):
        zero["zero_quantized_weights"] = True
    if name == "z3_qwqg":
        zero["zero_quantized_gradients"] = True
    if name == "z3_hpz":
        zero["zero_hpz_partition_size"] = int(hpz_size)
    return {
        "train_micro_batch_size_per_gpu": micro_batch,
        "gradient_accumulation_steps": grad_accum,
        "train_batch_size": micro_batch * grad_accum * world,
        "fp16": {"enabled": True, "loss_scale": 0, "initial_scale_power": 16, "loss_scale_window": 1000,
                 "hysteresis": 2, "min_loss_scale": 1},
        "bf16": {"enabled": False},
        "gradient_clipping": 0.0,
        "zero_optimization": zero,
        "zero_allow_untested_optimizer": True,
        "steps_per_print": 10**9,
        "wall_clock_breakdown": False,
        "prescale_gradients": False,
    }


def _optimizer_summary(engine):
    """Param groups of the client optimizer as DeepSpeed holds it (after ZeRO wrapping)."""
    inner = getattr(engine.optimizer, "optimizer", engine.optimizer)
    # (ZeRO-3 swaps its fp32 partitions into group["params"] only around step(), so no tensor count here)
    groups = [{"weight_decay": g.get("weight_decay"), "lr": g.get("lr"), "betas": list(g.get("betas", ())),
               "fused": g.get("fused")} for g in inner.param_groups]
    return {"class": f"{type(inner).__module__}.{type(inner).__name__}",
            "wrapper": type(engine.optimizer).__name__, "groups": groups}


def _loss_scale(engine):
    opt = engine.optimizer
    for name in ("cur_scale", "loss_scale"):
        v = getattr(opt, name, None)
        if v is not None:
            return float(v)
    scaler = getattr(opt, "loss_scaler", None)
    return float(scaler.cur_scale) if scaler is not None and hasattr(scaler, "cur_scale") else None


def run(args):
    import deepspeed

    device = init_dist(types.SimpleNamespace(device="cuda", timeout_min=args.timeout_min, max_ctas=None,
                                             min_ctas=None))
    deepspeed.init_distributed(dist_backend="nccl")  # reuses the process group torchrun + init_dist created
    rank, world = dist.get_rank(), dist.get_world_size()
    if args.qgz_fake_nodes:
        # Only read by ZeRO-3's qgZ gate (stage3.py) and its all-to-all groups (utils/groups.py,
        # runtime/comm/coalesced_collectives.py); device selection uses LOCAL_RANK, not this.
        from deepspeed.accelerator import get_accelerator
        get_accelerator().device_count = lambda: 1
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)  # identical init on every rank
    cfg = CONFIGS[args.model]
    seq = args.seq or cfg.block_size

    model = GPT(cfg, checkpoint=args.checkpoint).to(device)
    n_params = model.num_params()  # before ZeRO-3 replaces parameters by empty partition placeholders
    grad_bytes = sum(p.numel() * 4 for p in model.parameters())
    opt, fused = make_optimizer(model, args.lr, device, "fused")
    ds_cfg = ds_config(args.ds_config, args.micro_batch, args.grad_accum, world, cfg, args.reduce_bucket,
                       args.prefetch_bucket, args.persist_threshold, args.hpz_size)
    engine, _, _, _ = deepspeed.initialize(model=model, optimizer=opt, config=ds_cfg, dist_init_required=False)
    opt_summary = _optimizer_summary(engine)
    param_dtype = str(next(engine.module.parameters()).dtype)  # DeepSpeed fp16 mode: torch.float16
    if rank == 0:
        print(f"[ds] deepspeed {deepspeed.__version__} config {args.ds_config} zero {ds_cfg['zero_optimization']} "
              f"optimizer {opt_summary}", flush=True)

    data = make_data(args.data, args.micro_batch, seq, cfg.vocab_size, device, seed=args.seed + rank,
                     dist=args.dist, path=args.data_path)
    clock = Clock(True)
    last_loss, loss_log = [], []  # GPU scalars, reduced once at the end: no per-step sync

    def step():
        for _ in range(args.grad_accum):
            x, y = data.next()
            loss = engine(x, y)[1]  # keep only the loss (logits would stay alive into the next micro-step)
            engine.backward(loss)  # DeepSpeed scales by 1/gradient_accumulation_steps and the loss scale
            engine.step()  # optimizer step only at the accumulation boundary
        last_loss[:] = [loss.detach()]
        if args.loss_log:
            loss_log.append(loss.detach().float())

    def barrier():
        clock.sync()
        dist.barrier()

    for _ in range(args.warmup):
        step()
    barrier()
    skipped_after_warmup = int(getattr(engine, "skipped_steps", 0))

    win_ms, step_ms = [], []
    for _ in range(args.windows):
        barrier()
        marks = [clock.mark()]
        for _ in range(args.window_steps):
            step()
            marks.append(clock.mark())
        clock.sync()
        step_ms.append([clock.ms(marks[i], marks[i + 1]) for i in range(args.window_steps)])
        win_ms.append(clock.ms(marks[0], marks[-1]) / args.window_steps)

    loss_curve = None
    if loss_log:
        t = torch.stack(loss_log)
        dist.all_reduce(t)
        loss_curve = (t / world).tolist()
    val_loss = None
    if args.val_batches:
        vpath = os.path.join(os.path.dirname(data.path), "val.bin") if args.data != "synthetic" else None
        vdata = make_data(args.data, args.micro_batch, seq, cfg.vocab_size, device, seed=999 + rank,
                          dist=args.dist, path=vpath)
        engine.eval()
        acc = torch.zeros((), device=device)
        with torch.no_grad():
            for _ in range(args.val_batches):
                x, y = vdata.next()
                acc += engine(x, y)[1].float()
        engine.train()
        dist.all_reduce(acc)
        val_loss = float(acc / (world * args.val_batches))

    clock.sync()
    mine = {
        "rank": rank, "window_ms": win_ms, "step_ms": step_ms, "loss_last": float(last_loss[0]),
        "max_mem_alloc_gb": torch.cuda.max_memory_allocated(device) / 2**30,
        "max_mem_reserved_gb": torch.cuda.max_memory_reserved(device) / 2**30,
    }
    ranks = [None] * world
    dist.all_gather_object(ranks, mine)
    if rank != 0:
        return None

    win_max = [max(r["window_ms"][w] for r in ranks) for w in range(args.windows)]
    from env.meta import collect_meta
    zero = ds_cfg["zero_optimization"]
    per_node = 1 if args.qgz_fake_nodes else torch.cuda.device_count()
    qgz_active = bool(zero.get("zero_quantized_gradients")) and world // per_node > 1  # stage3.py qgZ gate
    qgz_desc = (", qgZ int4 all-to-all gradient reduce" if qgz_active else
                ", qgZ requested but inactive on one node (fp16 reduce-scatter)")
    hook_used = (f"deepspeed {deepspeed.__version__} {args.ds_config} (ZeRO-{zero['stage']}"
                 f"{', qwZ int8 weight all-gather' if zero.get('zero_quantized_weights') else ''}"
                 f"{qgz_desc if zero.get('zero_quantized_gradients') else ''}"
                 f"{', hpZ size %d' % zero['zero_hpz_partition_size'] if zero.get('zero_hpz_partition_size') else ''}"
                 f", fp16 params, reduce bucket {zero['reduce_bucket_size']:,})")
    result = {
        "kind": "train_run",
        "status": "ok",
        "meta": collect_meta(),
        "config": dict(vars(args), precision="fp16", strategy=f"deepspeed:{args.ds_config}"),
        "derived": {
            "world": world, "seq": seq, "n_params": n_params, "grad_bytes": grad_bytes,
            "tokens_per_step": world * args.micro_batch * args.grad_accum * seq,
            "hook_used": hook_used, "tracer_installed": False,
            "grad_scaler": {"final_scale": _loss_scale(engine),
                            "skipped_steps": int(getattr(engine, "skipped_steps", 0)),
                            "skipped_steps_after_warmup": int(getattr(engine, "skipped_steps", 0))
                            - skipped_after_warmup},
            "strategy": f"deepspeed:{args.ds_config}",
            "grad_reduce_dtype": "int4 (qgZ all-to-all; 1-D params fp16)" if qgz_active else "fp16 (DeepSpeed fp16 mode)",
            "qgz_active": qgz_active,
            "compute_dtype": "fp16 parameters (DeepSpeed .half(), not autocast); fp32 master in ZeRO optimizer",
            "optimizer": f"AdamW fused={fused} (client torch.optim.AdamW under DeepSpeed ZeRO)",
            "data": f"{args.data} ({args.dist})" if args.data == "synthetic"
            else f"{args.data} ({data.path}, {len(data.data)} tokens)",
            "data_meta": None if args.data == "synthetic" or data.meta is None else
            {k: data.meta.get(k) for k in ("source", "config", "splits", "tokenizer", "date", "script_commit")},
            "gpu_total_gb": torch.cuda.get_device_properties(device).total_memory / 2**30,
            "deepspeed": {"version": deepspeed.__version__, "config": ds_cfg, "optimizer": opt_summary,
                          "param_dtype": param_dtype, "qgz_fake_nodes": args.qgz_fake_nodes,
                          "torch_extensions_dir": os.environ.get("TORCH_EXTENSIONS_DIR")},
        },
        "loss_curve": loss_curve, "val_loss": val_loss,
        "step_ms": spread(win_max),
        "step_ms_rank0": spread(ranks[0]["window_ms"]),
        "ranks": ranks,
    }
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", newline="\n") as f:
            json.dump(result, f, indent=1)
    s = result["step_ms"]
    print(f"[train] {args.model} mb={args.micro_batch} accum={args.grad_accum} hook={hook_used} "
          f"step {s['median']:.1f} ms [{s['min']:.1f}, {s['max']:.1f}] "
          f"mem {mine['max_mem_reserved_gb']} GB loss {mine['loss_last']:.3f} "
          f"scale {result['derived']['grad_scaler']['final_scale']} "
          f"skipped {result['derived']['grad_scaler']['skipped_steps']}", flush=True)
    return result


def main(argv=None):
    args = parse_args(argv)
    try:
        run(args)
    except torch.OutOfMemoryError as e:
        rank = os.environ.get("RANK", "?")
        peak = torch.cuda.max_memory_reserved() / 2**30 if torch.cuda.is_available() else -1
        print(f"PAIA_OOM rank={rank} model={args.model} micro_batch={args.micro_batch} ds={args.ds_config} "
              f"peak_reserved_gb={peak:.2f} :: {str(e).splitlines()[0]}", flush=True)
        os._exit(3)
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
