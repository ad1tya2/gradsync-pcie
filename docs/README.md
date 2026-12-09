# Cheaper gradient sync on four consumer GPUs

*Team 22 · CS3.406 Programming AI Accelerators · December 2026*

Aditya R Shankar (2023111030) · Aditya Dasari (2023101051) · Sudarshan Nikhil (2023101094)

**Code:** [github.com/ad1tya2/gradsync-pcie](https://github.com/ad1tya2/gradsync-pcie) · **Slides:** [all three evaluations (PDF)](team22_slides.pdf)

> **TL;DR.** Training GPT-2 on four RTX 2080 Ti cards joined only by PCIe, we cut the time per training step by
> **50% at 350M parameters** (356 → 178 ms) and **68% at 774M** (1121 → 358 ms; 3.1× faster). Every gain came from
> sending fewer bytes and sending them at the right time, not from new ways to move the same bytes.

## The problem

Most distributed-training advice assumes datacenter GPUs with NVLink and lots of memory. Many people train on
**commodity GPUs**: our node has four RTX 2080 Ti (11 GB each), each on its own PCIe link, with no direct GPU-to-GPU
path. Every byte one GPU sends to another goes through host memory and crosses PCIe twice.

![Node topology: two CPU sockets, four GPUs on PCIe, data between GPUs goes through host memory](img/f01_topology.png)

On cards this small, **memory caps the batch**. Standard data parallelism (DDP) fits only 2 sequences per GPU at 350M
and does not fit 774M at all. With so little compute per step there is little to hide communication behind: stock
PyTorch DDP spends **over 40% of each step** waiting for gradients to sync. Larger batches are not an option on this
hardware, so the small-batch regime is the one we set out to make fast.

## What we tried

**1. New routes for the same bytes (did not help).** We first tried to beat NCCL, the standard GPU communication
library, by moving gradients differently: GPU copy engines, reducing on the CPU, splitting buckets, sending straight
from the matrix multiply. None won. NCCL already uses about 81% of the PCIe link, so there was little left to gain by
rerouting.

**2. Tail split (sending at the right time).** GPT-2 ties its input embedding to its output layer, so one large
weight gets gradient from both ends of the network. Stock DDP waits for both parts and sends one 150 MB bucket
*after* backward ends. We split it: the output-layer part is sent as soon as it is ready (at the start of backward),
and for the input part we send only the rows of the tokens actually in the batch (12.5 MB). Sync left after backward
halves (37.9 → 18.7 ms at 124M).

![Tail split: the output-layer gradient is sent first; only the batch's token rows are sent at the end](img/f05a_tail_idea.png)

**3. Sharding (ZeRO-2), plus one fix.** We moved to ZeRO-2 on PyTorch FSDP2: each GPU keeps a quarter of the optimizer
state, which saves ~4 GB per GPU at 350M and makes 774M fit. Profiling showed tail split's early send was *blocking* compute
under FSDP2, because it queued in front of FSDP's own gradient transfers. Giving it its own NCCL communicator halved
the exposed communication (52 → 26 ms per step) and made the step 8.6% faster.

**4. dz: send weight changes, not weights.** In ZeRO-2 every GPU re-downloads the full updated weights (fp16, 2
bytes per parameter) every step. In dz every GPU keeps its own fp16 copy of the model, and each GPU sends only the
**change** to its quarter, compressed to int8 (about 1 byte per parameter). Whatever int8 cannot represent is carried
into the next step (error feedback), so the copies never drift; they stay bit-for-bit identical on all GPUs (checked
with checksums).

![dz: each GPU computes delta = master − replica on its shard, sends it as int8, and every GPU adds it to its replica](img/f15_dz_idea.png)

At 774M this almost removes the time compute spends waiting on the link:

![Profiled 774M steps: stock FSDP2 waits 613 ms, ZeRO-2 113 ms, dz 29 ms](img/f20_timelines_774M.png)

**5. Even fewer bytes: g8b4.** We also compress gradients to int8 (g8) and the weight changes to int4 (b4), cutting
traffic from 4.0 to 1.56 bytes per parameter per step.

![int8 gradients and int4 weight deltas; bytes per parameter per step and 774M step times](img/f30_g8b4.png)

**6. A silent 2× slowdown inside NCCL.** Compressed data has odd sizes. NCCL copies in fast 16-byte chunks only if
every buffer address is a multiple of 16 bytes; otherwise it falls back to copying **one byte at a time**, costing
1.6–2.1× per transfer, with no warning. Padding each chunk to 16 bytes fixes it (int8 gradients at 774M: −5.4% padded
vs −1.4% unpadded).

![Unpadded chunks put 3 of 4 GPUs on byte-wide copies; padding to 16 bytes keeps every GPU on 16-byte copies](img/f31_align.png)

## Results

All rungs re-measured in **one job on one node**, 3 rounds each. Every step was faster than the one before in every
round.

![Step time per configuration at 350M and 774M, from stock baselines down to g8b4](img/ladder.png)

| Configuration | 350M (ms) | 774M (ms) |
|---|---:|---:|
| Stock baseline (DDP at 350M, FSDP2 at 774M) | 356.5 | 1121.0 |
| DDP, fp16 gradients | 285.2 | does not fit |
| ZeRO-2 (FSDP2, fp16) | 244.9 | 491.1 |
| + tail split, head on own communicator | 223.4 | — |
| dz, int8 weight deltas | 199.7 | 401.8 |
| g8b4: + int8 gradients, int4 deltas | **177.7 (−50%)** | **357.9 (−68%)** |

**Training quality.** With learning-rate warmup and cosine decay, int8 gradients and int4 deltas change validation
loss by no more than ±0.003 (350M, 5 seeds). At 774M, dz is also 1.37–1.66× faster than DeepSpeed's ZeRO-2, ZeRO-3
and ZeRO++ on the same node.

## Take-aways

- **On PCIe-only GPUs, send fewer bytes rather than looking for faster paths.** NCCL already uses most of the link.
- **When you send matters as much as what you send.** The tail split and the separate communicator helped only by
  moving work off the critical path.
- **Hidden communication is not free.** Even a fully overlapped transfer slows the compute kernels running beside it.
- **Small details are worth a lot:** 16-byte buffer alignment and a short warmup each decided whether a technique
  worked.

## Limitations and next steps

- dz keeps a full fp16 copy of the model on every GPU, so it trades memory for bandwidth. At 1.5B parameters that copy
  no longer fits comfortably in 11 GB and plain ZeRO wins. Shrinking dz's memory is the main next step.
- Gains are largest at small batches. With gradient accumulation dz still helps (−28% vs ZeRO-2 at 774M with 4
  accumulation steps) but less as compute per step grows.
- One node type (4× RTX 2080 Ti). Longer runs, more seeds and other GPUs are future work.

## Reproduce

Full code is in the [repository](https://github.com/ad1tya2/gradsync-pcie): `train/` (GPT training harness, ZeRO-2,
dz), `reorder/` (tail split), `bench/` (microbenchmarks).

<!-- Add more sections or figures below. Images live in docs/img/. -->
