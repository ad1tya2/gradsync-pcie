#!/bin/bash
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=24000M
#SBATCH --time=01:00:00
#SBATCH -J prep_data
#SBATCH -o logs/%x_%j.out
# Real text for train/: FineWeb-Edu sample-10BT, HF streaming, tiktoken gpt2,
# EOT between docs -> ~/paia_data/fineweb_edu_gpt2/{val.bin (5M tok), train.bin (200M tok), meta.json} (~410 MB).
# Not /scratch (node-local) and not the repo (code only). The GPU is unused.
# Idempotent: a re-run with complete outputs skips the download and only recomputes the vocab-touch stat.
# Also prints the fraction of the 50304 vocab rows touched per 4x8x1024-token batch: real vs uniform/Zipf synthetic.
# Outputs copied back: results/jobs/<id>_prep_data/{dataset_meta.json,vocab_touch.json}.
EXP=prep_data
source "${PAIA_REPO:-$SLURM_SUBMIT_DIR}/slurm/common.sh"

DATA="$HOME/paia_data/fineweb_edu_gpt2"
export HF_HOME="/scratch/$USER/paia/hf_home"   # off the home quota and outside $SCR (copy_back would grab its .json/.md)
mkdir -p "$DATA"

PY="$HOME/.venvs/paia/bin/python"
for mod in datasets tiktoken; do
    if ! python -c "import $mod" 2>/dev/null; then
        echo "[prep] installing $mod into $HOME/.venvs/paia"
        "$HOME/.local/bin/uv" pip install --python "$PY" "$mod"
    fi
done
python -c "import datasets, tiktoken, numpy, torch; tiktoken.get_encoding('gpt2'); print('[prep] datasets', datasets.__version__, 'tiktoken', tiktoken.__version__, 'numpy', numpy.__version__, 'torch', torch.__version__)"

python env/prepare_data.py --out "$DATA" --workers $(( ${SLURM_CPUS_ON_NODE:-8} - 1 )) \
    --touch-batches 50 --touch-out "$SCR/vocab_touch.json"
cp "$DATA/meta.json" "$SCR/dataset_meta.json"
ls -l "$DATA"
du -sh "$DATA"
