#!/bin/bash
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH -c 4
#SBATCH --mem=11G
#SBATCH --time=00:10:00
#SBATCH -J gpu_memtest
#SBATCH -o logs/%x_%j.out
# GPU health check (bench/gpu_memtest.py) — pass the node with -w.
EXP=memtest
source "${PAIA_REPO:-$SLURM_SUBMIT_DIR}/slurm/common.sh"
set +e
torchrun --standalone --nproc_per_node=4 bench/gpu_memtest.py "$SCR" 2>&1 | grep -E '^\{|Error|error' | head -20
echo "== done"
