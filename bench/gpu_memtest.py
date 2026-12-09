"""Quick GPU health check, one process per GPU (torchrun --standalone --nproc_per_node=4):
fill almost all free memory with a deterministic pattern, verify it (3 passes, different seeds), then check that a
repeated fp16 GEMM gives bit-identical results.

    torchrun --standalone --nproc_per_node=4 bench/gpu_memtest.py OUT_DIR
"""
import json
import os
import sys
import time

import torch

from env.meta import collect_meta

rank = int(os.environ.get("LOCAL_RANK", 0))
torch.cuda.set_device(rank)
dev = torch.device("cuda", rank)
res = {"rank": rank, "gpu": torch.cuda.get_device_name(rank), "bus": torch.cuda.get_device_properties(rank).pci_bus_id,
       "errors": {}, "ok": True}
t0 = time.time()

# 1. memory pattern test over ~all free memory, in 256 MiB blocks of int32
BLOCK = 64 << 20  # int32 elements = 256 MiB
# One int32 base pattern; each block gets pattern ^ key written in place, so the test needs no big temporaries
#.
idx = (torch.arange(BLOCK, dtype=torch.int64, device=dev) * 2654435761 & 0x7FFFFFFF).to(torch.int32)
blocks = []
free, _ = torch.cuda.mem_get_info(dev)
while free > 800 << 20:  # leave room for one 256 MiB compare temporary + GEMM workspace later freed
    try:
        blocks.append(torch.empty(BLOCK, dtype=torch.int32, device=dev))
    except torch.OutOfMemoryError:
        break
    free, _ = torch.cuda.mem_get_info(dev)
res["tested_GB"] = round(len(blocks) * BLOCK * 4 / 2**30, 2)
for p, seed in enumerate((0x5A5A5A5A, 0x12345678, 0x0F0F0F0F)):
    for b, t in enumerate(blocks):
        torch.bitwise_xor(idx, (b * 97 + seed) & 0x7FFFFFFF, out=t)
    torch.cuda.synchronize()
    bad = 0
    for b, t in enumerate(blocks):
        t.bitwise_xor_((b * 97 + seed) & 0x7FFFFFFF)  # back to the base pattern if memory held
        bad += int(torch.ne(t, idx).sum().item())
    res["errors"][f"pattern_pass{p}"] = bad
del blocks, idx
torch.cuda.empty_cache()

# 2. repeated fp16 GEMM must be bit-identical
g = torch.Generator(device=dev).manual_seed(rank)
a = torch.randn(8192, 8192, device=dev, dtype=torch.float16, generator=g)
b = torch.randn(8192, 8192, device=dev, dtype=torch.float16, generator=g)
ref = a @ b
mism = 0
for _ in range(40):
    mism += int(((a @ b) != ref).any().item())
res["errors"]["gemm_mismatch_runs"] = mism
res["ok"] = all(v == 0 for v in res["errors"].values())
res["seconds"] = round(time.time() - t0, 1)
print(json.dumps(res), flush=True)

out = sys.argv[1]
with open(os.path.join(out, f"memtest_rank{rank}.json"), "w") as f:
    json.dump({"meta": collect_meta() if rank == 0 else None, **res}, f, indent=2)
sys.exit(0 if res["ok"] else 3)
