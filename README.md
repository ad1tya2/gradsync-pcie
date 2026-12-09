# gradsync-pcie

**Cheaper gradient synchronization for small-batch GPT training on consumer GPUs joined only by PCIe.**

Code from a course project in *Programming AI
Accelerators* (PAIA) at IIIT Hyderabad. The target machine is a node with 4× RTX 2080 Ti (11 GB, sm_75). Each GPU
sits on its own PCIe Gen3 x16 root port. There is no NVLink, no PCIe switch and no peer-to-peer access, so every
byte NCCL moves between GPUs passes through host memory. We train GPT-2-style models (124M, 350M, 774M, 1.5B) at the
small micro-batches that fit in 11 GB, where gradient sync is a large share of each step.

## Headline

All configurations re-timed in one job on one node: micro-batch 2, accumulation 1, fp16
autocast, FineWeb-Edu, 3 rotated rounds, steady-state step time.

| 350M | step ms | vs stock DDP |
|---|---|---|
| PyTorch DDP, stock (fp32 all-reduce) | 356.5 | — |
| DDP + fp16 compression hook | 285.2 | −20.2% |
| ZeRO-2 (FSDP2, fp16 reduce-scatter/all-gather, prefetch 2) | 244.9 | −31.3% |
| ZeRO-2 + tail split, head all-reduce on its own communicator | 223.4 | −37.3% |
| **dz**: weight replicas + int8 weight-delta all-gather | 199.7 | −44.0% |
| dz + int4 deltas + int8 gradient reduce-scatter (**g8b4**) | **177.7** | **−50.3%** |

| 774M (DDP does not fit) | step ms | vs stock FSDP2 |
|---|---|---|
| PyTorch FSDP2 default (ZeRO-3, fp32 comm) | 1121.0 | — |
| ZeRO-2 (FSDP2, fp16 comm, prefetch 2) | 491.1 | −56.1% |
| **dz** | 401.8 | −64.3% |
| **g8b4** | **357.9** | **−68.2%** |

Every rung beats the one before it in every round. Quality: over 3 seeds at 350M (1,505 steps) and 2 seeds at 774M
(1,005 steps), dz's validation loss is within run-to-run noise of the baseline. The int8 gradient path needs
LR warmup + cosine decay to avoid a loss spike. Midterm slides: [`slides/midterm.pdf`](slides/midterm.pdf);
figures from the final presentation are in [`figures/`](figures/).

![g8b4: int8 gradients and int4 weight deltas](figures/f30_g8b4.png)

## What we found

- **The hardware is the limit, not NCCL's transport.** On idle GPUs, nothing beat NCCL: we tried copy-engine
  staging, CPU reduction, SM zero-copy and splitting buckets across routes. NCCL's ring already uses about 81% of
  each GPU's bidirectional PCIe link.
- **Compute starves NCCL, not the reverse.** NCCL barely slows a concurrent GEMM. Backward compute, though, slows
  NCCL's reduction about 1.3× per bucket.
- **Tail split** (ours): the tied embedding/LM-head gradient is split into an early dense all-reduce of the head
  and a late fp16 per-token all-gather of the embedding lookup rows. This shortens the post-backward tail (`reorder/tail_split.py`).
- **ZeRO-2 on FSDP2**: fp16 reduce-scatter in backward, sharded AdamW and a prefetched fp16 weight all-gather.
  This is about 2× faster than PyTorch's default FSDP2 at 774M (`train/zero2.py`).
- **dz** (ours): every GPU keeps a persistent fp16 replica of the full weights. After the sharded optimizer step,
  each owner all-gathers only the int8 (or int4) *difference* between its master shard and the replica, with
  exact error feedback. Coalescing 4 blocks per all-gather call is what makes int8 pay off on this link (`train/delta_z.py`).
- **int8 gradient reduce-scatter** (`--dz-grad-bits 8`): blockwise int8 all-to-all with a Triton dequant-sum
  (similar in spirit to ZeRO++ qgZ).
- **A NCCL alignment pitfall:** int8 all-gather/all-to-all payloads that are not 16-byte aligned fall off NCCL's
  fast path. Padding them to 16 bytes recovered several percent.
- **Against DeepSpeed:** dz is 1.37× faster than the best DeepSpeed ZeRO/ZeRO++ config at 774M and 1.44× at 350M.
- **What did not pay off:** copy-engine/CPU routes, priority buckets,
  fusing the gradient send into a CUTLASS dW-GEMM epilogue, BFP8 block-floating-point reduce-scatter at
  the FSDP boundary, token coalescing, one-step-stale gradients, deferring late blocks
  and NCCL channel/protocol knobs.

## Repository layout

```
train/         training harness: GPT model, data loader, DDP / ZeRO-2 / dz strategies, comm hooks
  train.py       entry point (torchrun)
  zero2.py       ZeRO-2 on FSDP2
  delta_z.py     dz: replicas + quantized weight-delta all-gather, int8 gradient reduce-scatter
reorder/       tail split and token coalescing, with numerics checks
compression/   BFP8 block-floating-point codec (CUDA + CPU reference) and reduce-scatter
matmul/        CUTLASS sm_75 dW GEMM with a fused epilogue (needs scripts/get_cutlass.sh)
bench/         microbenchmarks: copy routes, contention, NCCL alignment, step breakdown, memory peaks
env/           environment setup, provenance metadata, FineWeb-Edu tokenization
slurm/         job prologue (common.sh), the headline ladder, data prep, GPU memtest
tests/         pytest suite (mostly CPU/gloo; GPU tests need one CUDA GPU)
figures/       figures from the presentations
slides/        midterm presentation (PDF)
```

Each job writes its outputs and provenance (node, driver, versions, commit) to `results/jobs/<jobid>_<exp>/`.

## Setup

Software used throughout: Python 3.12, PyTorch 2.14.1+cu126, NCCL 2.29.3, CUDA 12.6 toolkit (for the JIT-compiled
extensions), Triton (bundled with PyTorch).

```bash
# Python env at ~/.venvs/paia (uses uv); or install torch 2.14.1 (cu126), numpy, tiktoken, pytest, ninja yourself
bash env/setup_venv.sh
export CUDA_HOME=/usr/local/cuda-12.6

# Tokenized FineWeb-Edu sample (200M train / 5M val GPT-2 tokens, ~410 MB) -> ~/paia_data/fineweb_edu_gpt2
python env/prepare_data.py            # or: sbatch slurm/prep_data.sbatch

# Optional: CUTLASS headers for matmul/ (pinned v3.5.1)
bash scripts/get_cutlass.sh
```

Set `PAIA_DATA_DIR` if the data is not under `~/paia_data`.

## Running

A single training/timing run on 4 GPUs:

```bash
export PYTHONPATH=$PWD TORCH_NCCL_HIGH_PRIORITY=1
# 350M, dz with int4 deltas + int8 gradients (g8b4)
torchrun --standalone --nproc_per_node=4 -m train.train --model 350M --micro-batch 2 --grad-accum 1 \
    --precision fp16 --data fineweb --warmup 5 --windows 5 --window-steps 10 \
    --strategy dz --optim fused --dz-coalesce 4 --dz-bits 4 --dz-grad-bits 8 --out run.json
# ZeRO-2 baseline
torchrun --standalone --nproc_per_node=4 -m train.train --model 350M --micro-batch 2 --precision fp16 \
    --data fineweb --strategy zero2 --zero2-dtype fp16 --zero2-prefetch 2 --optim fused --out z2.json
```

`python -m train.train --help` lists all options. The full config list of the headline ladder is in
`slurm/ladder.sbatch` (`config_args`).

**On a Slurm cluster**, submit from the repository root:

```bash
mkdir -p logs && sbatch slurm/ladder.sbatch
```

The scripts request one full node (`--nodes=1 --gres=gpu:4`). Add your site's account, partition and QoS on the
command line (`sbatch -A ... -p ...`). `slurm/common.sh` activates the env (`PAIA_VENV`, default `~/.venvs/paia`),
sets `CUDA_HOME` (default `/usr/local/cuda-12.6`), records provenance in `meta.json`,
checks that every allocated GPU is a 2080 Ti (`PAIA_ANY_GPU=1` skips this), and copies small outputs back from
node-local scratch. Set `PAIA_REPO` if you do not submit from the repository root.

**Tests:** `python -m pytest -q tests` (GPU tests skip without CUDA).


## Notes and caveats

- The target is the small-batch regime. At larger micro-batches or with gradient accumulation, compute hides more of
  the sync and dz's gain shrinks.
- Speed comparisons use paired, interleaved rounds within a job. Across jobs, nodes and drivers, timings drift by
  several percent. We treat differences under 3% as noise unless they are paired and consistent in sign.
- Quality checks are short runs with few seeds. They rule out gross divergence; they are not a long-run
  accuracy-parity claim.

## Authors

Team 22, PAIA (Programming AI Accelerators), IIIT Hyderabad, 2026: Aditya R Shankar, Aditya Dasari, Sudarshan Nikhil.

## License

MIT, see [LICENSE](LICENSE). `scripts/get_cutlass.sh` fetches NVIDIA CUTLASS, which is under its own BSD-3-Clause
license.
