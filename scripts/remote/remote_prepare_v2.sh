#!/usr/bin/env bash
set -euo pipefail

root="${REMOTE_ROOT:-/opt/data/private/cortex_workspace}"
cd "${PROJECT_ROOT:-$(dirname "$0")/../..}"
export PYTHONPATH="$PWD:${PYDEPS_DIR:-$root/pydeps}:${PYTHONPATH:-}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
py="${PYTHON_BIN:-$root/venv_cortex/bin/python}"
if [[ ! -x "$py" && -z "${PYTHON_BIN:-}" ]]; then py=python3; fi

exec "$py" -u scripts/remote/prepare_v2_datasets.py \
  --cache-dir "${DATA_CACHE_DIR:-$root/data/hf_cache}" \
  --out-dir "${V2_SPLITS_DIR:-$root/data/v2_splits}" \
  --local-probes-dir "data/probes" \
  --model-dir "${MODEL_DIR:-$root/models/Qwen2.5-3B-Instruct}" "$@"
