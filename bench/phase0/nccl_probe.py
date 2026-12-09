"""NCCL probe: tiny 4-GPU all-reduce under NCCL_DEBUG=INFO to see which transport NCCL picks per pair,
plus a coarse all-reduce time vs size table (sanity only; bench/routes.py measures properly).

    torchrun --standalone --nproc_per_node=4 bench/phase0/nccl_probe.py OUT_DIR
"""
import json
import os
import sys

import torch
import torch.distributed as dist

OUT = sys.argv[1]
dist.init_process_group("nccl")
rank, world = dist.get_rank(), dist.get_world_size()
torch.cuda.set_device(rank)
dev = torch.device("cuda", rank)

x = torch.ones(1024, device=dev)
dist.all_reduce(x)
assert x[0].item() == world

rows = []
for mb in [1, 4, 16, 64]:
    n = mb * (1 << 20) // 4
    t = torch.ones(n, device=dev)
    for _ in range(3):
        dist.all_reduce(t)
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(5):
        dist.barrier()
        s.record()
        dist.all_reduce(t)
        e.record()
        e.synchronize()
        ts.append(s.elapsed_time(e))
    ts.sort()
    # bus bandwidth convention (nccl-tests): algbw * 2(n-1)/n
    algbw = mb * (1 << 20) / (ts[2] / 1e3) / 1e9
    rows.append({"MB": mb, "median_ms": round(ts[2], 3), "min_ms": round(ts[0], 3), "max_ms": round(ts[-1], 3),
                 "busbw_GBps": round(algbw * 2 * (world - 1) / world, 2)})

if rank == 0:
    with open(os.path.join(OUT, "nccl_probe.json"), "w") as f:
        json.dump({"nccl": torch.cuda.nccl.version(), "world": world, "fp32_allreduce": rows}, f, indent=2)
    print(json.dumps(rows), flush=True)
dist.destroy_process_group()
