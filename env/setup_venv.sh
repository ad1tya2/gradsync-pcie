#!/usr/bin/env bash
# Build the Python env at ~/.venvs/paia (torch 2.14.1 + cu126, uv). Run where there is internet. Log: ~/uv_torch.log
#   setsid nohup bash env/setup_venv.sh > ~/uv_torch.log 2>&1 &
set -u
export PATH="$HOME/.local/bin:$PATH" PYTHONNOUSERSITE=1
P="$HOME/.venvs/paia/bin/python"
[ -x "$P" ] || uv venv "$HOME/.venvs/paia" --python 3.12
# torch only from the cu126 index: with an extra PyPI index uv prefers PyPI's default (CUDA 13) wheels
uv pip install --python "$P" --index-url https://download.pytorch.org/whl/cu126 torch==2.14.1 \
  && uv pip install --python "$P" numpy tiktoken pytest ninja
rc=$?
uv cache clean
"$P" -c 'import torch; print("torch", torch.__version__, "cuda", torch.version.cuda, "nccl", torch.cuda.nccl.version())'
echo "EXIT $rc"
