#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3.11}"
VENV_PATH="${MEMFLOW_KVPRESS_VENV:-.venv-kvpress}"
MODEL_ID="${MEMFLOW_RESTOREKV_MODEL:-Qwen/Qwen3-8B}"

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "NVIDIA driver tools were not found. Run this setup on a CUDA Linux host." >&2
  exit 2
fi
if ! "$PYTHON_BIN" --version >/dev/null 2>&1; then
  echo "Python 3.11 is required for this pinned CUDA research environment." >&2
  exit 2
fi

"$PYTHON_BIN" -m venv "$VENV_PATH"
# shellcheck disable=SC1091
source "$VENV_PATH/bin/activate"
python -m pip install --upgrade pip
python -m pip install -e '.[api]'
python -m pip install 'torch==2.8.0' --index-url https://download.pytorch.org/whl/cu128
python -m pip install 'kvpress==0.5.5'
python scripts/check_kvpress_cuda.py --model "$MODEL_ID"

echo "CUDA research environment is ready. Model weights have not been downloaded."
