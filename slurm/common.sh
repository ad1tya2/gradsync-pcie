# Sourced by every sbatch script, right after the #SBATCH lines:
#     EXP=short_name; source "${PAIA_REPO:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
# Gives: a clean env (venv, CUDA 12.6, no user-site), $SCR (node-local /scratch dir for big/raw output),
# $OUT (<repo root>/results/jobs/<jobid>_<exp>, small files only), meta.json in $OUT,
# and an EXIT trap that copies small outputs from $SCR into $OUT before the job ends.
set -eo pipefail

: "${EXP:?set EXP=<short experiment name> before sourcing slurm/common.sh}"
# Repo root: $PAIA_REPO, else the directory sbatch was run from (submit from the repo root).
PROJ="${PAIA_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONPATH="$PROJ"
# CUDA's default order is fastest-first: on one node torch's cuda:0 was the RTX 4070 in slot 82:00.
# PCI order makes cuda:i == nvidia-smi index i == bus order (02, 03 on socket 0; 82, 83 on socket 1).
export CUDA_DEVICE_ORDER=PCI_BUS_ID
# Drop everything the login shell put on LD_LIBRARY_PATH (stale NCCL/CUDA libraries).
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.6}"   # CUDA 12.6 toolkit (nvcc for the extensions)
export PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$CUDA_HOME/lib64"
export TORCH_EXTENSIONS_DIR="$HOME/.cache/torch_extensions_paia"
# shellcheck disable=SC1091
source "${PAIA_VENV:-$HOME/.venvs/paia}/bin/activate"

JOBTAG="${SLURM_JOB_ID:-nojob}_${EXP}"
SCR="/scratch/$USER/paia/$JOBTAG"
OUT="$PROJ/results/jobs/$JOBTAG"
# Some nodes have a full /scratch: fall back to node-local /tmp (small outputs only).
scratch_ready() {
    local free_kb
    mkdir -p "$1" 2>/dev/null || return 1
    free_kb=$(df -Pk "$1" | awk 'NR == 2 {print $4}')
    [ "${free_kb:-0}" -ge 1048576 ] || return 1
    # mkdir may succeed with no space left for log data (or when a quota is exhausted).
    dd if=/dev/zero of="$1/.paia_write_probe" bs=4096 count=1 status=none 2>/dev/null || return 1
    rm -f "$1/.paia_write_probe"
}
if ! scratch_ready "$SCR"; then
    SCR="/tmp/$USER/paia/$JOBTAG"
    scratch_ready "$SCR" || { echo "[common.sh] ABORT: neither /scratch nor /tmp has writable space" >&2; exit 1; }
    echo "[common.sh] WARNING: /scratch full or not writable on $(hostname), using $SCR"
fi
mkdir -p "$OUT"
# Every result records the code version: SYNCED_COMMIT if present, else git HEAD.
[ -s "$PROJ/SYNCED_COMMIT" ] || git -C "$PROJ" rev-parse --short=12 HEAD > "$PROJ/SYNCED_COMMIT" 2>/dev/null || true
# per-job Triton kernel cache on node scratch, so 4 ranks do not compile into one shared $HOME cache
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$SCR/triton_cache}"
mkdir -p "$TRITON_CACHE_DIR"

copy_back() {
    local rc=$?
    # Small, human-useful files only; traces and raw dumps stay on /scratch (purged after 7 days).
    ( cd "$SCR" && find . -type f -size -5M \
        \( -name '*.json' -o -name '*.jsonl' -o -name '*.csv' -o -name '*.md' -o -name '*.txt' -o -name '*.png' -o -name '*.log' \) \
        ! -name '*trace*' -exec cp --parents {} "$OUT/" \; ) || true
    echo "[common.sh] exit=$rc copied small outputs $SCR -> $OUT"
}
trap copy_back EXIT

echo "[common.sh] job=$SLURM_JOB_ID host=$(hostname) exp=$EXP commit=$(cat "$PROJ/SYNCED_COMMIT" 2>/dev/null || echo unknown)"
# Which sockets did SLURM give us CPUs on? With -c 16 it handed out socket 0 only, so every rank's
# "local" staging memory landed on NUMA node 0 and the GPUs on socket 1 crossed QPI. Measurement jobs that stage
# through host memory set PAIA_NEED_BOTH_SOCKETS=1 (with --ntasks=2 --ntasks-per-socket=1 -c N) and abort otherwise.
python - <<'PY'
import os, sys
cpus = sorted(os.sched_getaffinity(0))
per = {n: sorted(set(cpus) & {int(c) for r in open(f"/sys/devices/system/node/node{n}/cpulist").read().strip().split(",")
                              for c in (range(int(r.split("-")[0]), int(r.split("-")[-1]) + 1))})
       for n in (0, 1)}
print(f"[common.sh] cpus per NUMA node: node0={len(per[0])} node1={len(per[1])}  {per}")
if os.environ.get("PAIA_NEED_BOTH_SOCKETS") == "1" and not (per[0] and per[1]):
    sys.exit("[common.sh] ABORT: need CPUs on both sockets (use #SBATCH --ntasks=2 --ntasks-per-socket=1 -c N; block:cyclic does not spread)")
PY
python "$PROJ/env/meta.py" "$OUT/meta.json" >/dev/null
# Fail fast if the env is broken, before burning GPU time.
# Nodes tagged 2080ti are not uniform (one had 2x 2080 Ti + 1x 3080 + one GPU missing, driver 580),
# so also require every allocated GPU to be visible and to be a 2080 Ti. PAIA_ANY_GPU=1 skips that (node survey).
python - <<'PY'
import os, sys, torch
want = len([d for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d])
n = torch.cuda.device_count()
names = [torch.cuda.get_device_name(i) for i in range(n)]
print(f"[common.sh] torch {torch.__version__} cuda {torch.version.cuda} nccl {torch.cuda.nccl.version()} "
      f"gpus {n}/{want} {names} sm_75 {'sm_75' in torch.cuda.get_arch_list()}")
ok = torch.cuda.is_available() and "sm_75" in torch.cuda.get_arch_list()
if os.environ.get("PAIA_ANY_GPU") != "1":
    ok = ok and n == want and all("2080 Ti" in x for x in names)
sys.exit(0 if ok else 1)
PY
cd "$PROJ"
