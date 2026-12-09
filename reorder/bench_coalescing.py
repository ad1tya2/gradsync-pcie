"""Lookup-only coalescing reference benchmark; run on four allocated GPUs.

Includes forward grouping/count exchange, fp32 aggregation, padding, gathers, and
exact TailSplit reconstruction. The dense head all-reduce and transformer are
excluded; full-step timing comes from train/train.py with lookup_coalesce=true.
Synthetic gradient vectors, real FineWeb-Edu IDs. Data loading and independent
unique-count diagnostics are outside this microbenchmark's timer. All model
forward preprocessing is inside the full training harness's step timer.
"""
import argparse
import datetime
import gc
import json
import os
import statistics
import time

import torch
import torch.distributed as dist
from torch import nn

from env.meta import collect_meta
from reorder.tail_split import TailSplit
from train.data import make_data


def spread(xs):
    return {"median": statistics.median(xs), "min": min(xs), "max": max(xs), "n": len(xs)}


def fake_model(vocab, dim, device):
    model = nn.Module()
    model.transformer = nn.Module()
    model.transformer.wte = nn.Embedding(vocab, dim, device=device)
    model.lm_head = nn.Linear(dim, vocab, bias=False, device=device)
    model.lm_head.weight = model.transformer.wte.weight
    return model


def benchmark(a, dev, coalesce, dtype):
    rank, world = dist.get_rank(), dist.get_world_size()
    model = fake_model(a.vocab, a.dim, dev)
    handle = TailSplit(model, lookup_mode="allgather", lookup_dtype=dtype,
                       lookup_coalesce=coalesce)
    handle._alloc_bufs(dev, torch.float32)
    data = make_data("fineweb", a.micro_batch, a.seq, a.vocab, dev,
                     seed=a.seed + rank, path=a.data_path)
    gen = torch.Generator(device=dev).manual_seed(a.seed + rank)
    dx = torch.randn(a.micro_batch, a.seq, a.dim, device=dev, generator=gen) * a.grad_scale
    samples, unique_counts = [], []
    torch.cuda.reset_peak_memory_stats(dev)
    for i in range(a.warmup + a.samples):
        ids, _ = data.next()
        # Independent distribution diagnostics are not part of the implementation.
        # Coalescing itself repeats grouping INSIDE the timed region.
        u = torch.tensor([ids.unique().numel()], device=dev, dtype=torch.int64)
        us = torch.empty(world, device=dev, dtype=torch.int64)
        dist.all_gather_into_tensor(us, u)
        counts = us.tolist()
        # Production already has an early-head accumulator; initialize the stand-in
        # outside the lookup-only timer instead of charging an extra dense zero.
        handle.buf.zero_()
        torch.cuda.synchronize(dev)
        dist.barrier()
        begin, prepared_at, end = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        start = time.perf_counter()
        begin.record()
        prepared = handle._prepare_lookup(ids)
        prepared_at.record()
        handle._micro_sync = True
        handle._lookup_backward(ids, dx, prepared)
        for work in handle._look_work:
            work.wait()
        rows = handle._reconstruct_lookup()
        # Include averaging and addition, as finalize does, without the dense head.
        handle.buf.add_(rows, alpha=1.0 / world)
        end.record()
        end.synchronize()
        wall_ms = (time.perf_counter() - start) * 1e3
        if i >= a.warmup:
            unique_counts.append(counts)
            samples.append([begin.elapsed_time(end), begin.elapsed_time(prepared_at),
                            prepared_at.elapsed_time(end), wall_ms])
        handle._look_work = None
        del rows, prepared
    stats = handle.report()
    mine = {"rank": rank, "samples_ms": samples, "unique_counts": unique_counts,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(dev),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(dev),
            "lookup_stats": stats.get("lookup_stats", [])[-a.samples:]}
    ranks = [None] * world
    dist.all_gather_object(ranks, mine)
    # Ranks are synchronized by the gather; report the slowest rank per sample.
    columns = ("lookup_total_ms", "forward_prepare_ms", "backward_tail_ms", "host_wall_ms")
    result = {"lookup_coalesce": coalesce, "lookup_dtype": dtype,
              "timings": {name: spread([max(r["samples_ms"][i][j] for r in ranks)
                                         for i in range(a.samples)])
                          for j, name in enumerate(columns)},
              "ranks": ranks, "transform_report": stats}
    del handle, model
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--micro-batch", type=int, default=8)
    p.add_argument("--seq", type=int, default=1024)
    p.add_argument("--vocab", type=int, default=50304)
    p.add_argument("--dim", type=int, default=768)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--samples", type=int, default=50)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--grad-scale", type=float, default=1024,
                   help="synthetic per-occurrence gradient magnitude; sums may exceed fp16 range")
    p.add_argument("--data-path", default=None)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if a.samples < 1 or a.warmup < 3:
        p.error("need samples >= 1 and warmup >= 3")
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    dev = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(dev)
    dist.init_process_group("nccl", device_id=dev, timeout=datetime.timedelta(minutes=5))
    if dist.get_world_size() != 4:
        raise ValueError("this experiment requires four GPUs")
    runs = []
    for dtype in ("fp32", "fp16"):
        for coalesce in (False, True):
            runs.append(benchmark(a, dev, coalesce, dtype))
    if dist.get_rank() == 0:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", newline="\n") as f:
            json.dump({"kind": "coalescing_lookup_microbench", "meta": collect_meta(),
                       "config": vars(a), "world": 4,
                       "scope": "FineWeb IDs, synthetic fp32 gradients; lookup only; all preprocessing included",
                       "runs": runs}, f, indent=1)
        for r in runs:
            print(f"[bench_coalescing] coalesce={r['lookup_coalesce']} dtype={r['lookup_dtype']} "
                  f"lookup ms={r['timings']['lookup_total_ms']}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
