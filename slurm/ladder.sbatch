#!/bin/bash
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --ntasks=2
#SBATCH --ntasks-per-socket=1
#SBATCH -c 8
#SBATCH --mem=46G
#SBATCH --time=01:40:00
#SBATCH -J ladder
#SBATCH -o logs/%x_%j.out
# Headline ladder: every configuration on the same node in the same job, 3 rotated rounds.
#   350M mb 2: ddp_stock -> ddp_fp16 -> ddp_best -> z2 -> z2_ts_sep -> dz -> dz4 -> g8 -> g8b4
#   774M mb 2 (no checkpointing; DDP does not fit): fsdp_stock (FSDP2 default) -> z2 -> dz -> dz4 -> g8 -> g8b4
# Timing only (no quality check). Steady-state step time
# (bench/steady.py), table by train/analyze_ladder.py. Every run under timeout.
# 15 configs x 3 rounds = 45 runs; 350M ~0.8 min, 774M ~1.2 min (stock FSDP2 ~2 min) -> ~45-50 min;
# wall 100 min (2x).
EXP=ladder
export PAIA_NEED_BOTH_SOCKETS=1
source "${PAIA_REPO:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
export OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$SCR/runs" "$SCR/memtest"
echo "== GPU memtest"
torchrun --standalone --nproc_per_node=4 bench/gpu_memtest.py "$SCR/memtest" > "$SCR/memtest.log" 2>&1
mrc=$?
grep -E '^\{' "$SCR/memtest.log" | cut -c1-220
[ $mrc -eq 0 ] || { echo "== MEMTEST FAILED (rc $mrc) on $(hostname): bad GPU, no timing"; exit 1; }
set +e
TS="--model-transform reorder.tail_split:apply --model-transform-arg lookup_mode=allgather --model-transform-arg head_dtype=fp16 --model-transform-arg lookup_dtype=fp16"
DZ="--strategy dz --optim fused --dz-coalesce 4"
config_args() {
    case "$1" in
        ddp_stock)  echo "--hook stock" ;;
        ddp_fp16)   echo "--hook train.baseline_hooks:fp16" ;;
        ddp_best)   echo "--hook train.baseline_hooks:fp16 --bucket-cap-mb 100 $TS --model-transform-arg head_transport=nccl --min-ctas 4 --max-ctas 32" ;;
        fsdp_stock) echo "--strategy zero2 --zero2-dtype fp32 --zero2-reshard --zero2-prefetch 0 --optim fused" ;;
        z2)         echo "--strategy zero2 --zero2-dtype fp16 --zero2-prefetch 2 --optim fused" ;;
        z2_ts_sep)  echo "--strategy zero2 --zero2-dtype fp16 --zero2-prefetch 2 --optim fused $TS --model-transform-arg head_transport=nccl_sep" ;;
        dz)         echo "$DZ --dz-bits 8" ;;
        dz4)        echo "$DZ --dz-bits 4" ;;
        g8)         echo "$DZ --dz-bits 8 --dz-grad-bits 8" ;;
        g8b4)       echo "$DZ --dz-bits 4 --dz-grad-bits 8" ;;
    esac
}
run() {  # model cfg round
    local m=$1 cfg=$2 r=$3 name="${1}_${2}_r${3}"
    # shellcheck disable=SC2046
    timeout -k 30 "${RUN_TIMEOUT:-360}" env TORCH_NCCL_HIGH_PRIORITY=1 torchrun --standalone --nproc_per_node=4 \
        -m train.train --model "$m" --micro-batch 2 --grad-accum 1 --precision fp16 --bucket-cap-mb 25 --warmup 5 \
        --windows 5 --window-steps 10 --data fineweb --label "${cfg}_r$r" $(config_args "$cfg") \
        --out "$SCR/runs/$name.json" > "$SCR/runs/$name.log" 2>&1
    local rc=$?
    grep -E "^\[train\]|PAIA_OOM" "$SCR/runs/$name.log" | tail -1 | sed "s/ transform=.* step / step /"
    [ $rc -eq 0 ] || { echo "== FAILED rc=$rc $name"; tail -15 "$SCR/runs/$name.log"; }
}
L3="ddp_stock ddp_fp16 ddp_best z2 z2_ts_sep dz dz4 g8 g8b4"
L7="fsdp_stock z2 dz dz4 g8 g8b4"
rot() {  # list round -> list rotated by a third of its length per round
    local -a a=($1); local n=${#a[@]} k=$(( ($2 - 1) * n / 3 )) out=""
    for ((i = 0; i < n; i++)); do out="$out ${a[$(( (i + k) % n ))]}"; done
    echo "$out"
}
for r in 1 2 3; do
    for c in $(rot "$L3" $r); do echo "== 350M $c r$r"; run 350M "$c" $r; done
    for c in $(rot "$L7" $r); do echo "== 774M $c r$r"; run 774M "$c" $r; done
done
python -m train.analyze_ladder "$SCR" --out "$SCR/ladder.md"
echo "== done"
