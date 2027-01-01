#!/usr/bin/env bash
set -euo pipefail

export REMOTE_ROOT="${REMOTE_ROOT:-/opt/data/private/cortex_workspace}"
PROJECT_ROOT="${PROJECT_ROOT:-${REMOTE_ROOT}/project}"
PY="${PYTHON_BIN:-${REMOTE_ROOT}/venv_cortex/bin/python}"
V2="${V2_SPLITS_DIR:-${REMOTE_ROOT}/data/v2_splits}"
RUNS="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"

cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

nvidia-smi --query-gpu=uuid,name,memory.total,memory.free --format=csv

echo "=== [1/2] Exp-08 Qwen2.5-3B Full 36-Layer Atlas (ridge_lambda=0.1) ==="
"${PY}" -u -m src.analysis.exp08_full_atlas \
  --model-dir "${REMOTE_ROOT}/models/Qwen2.5-3B-Instruct" \
  --v2-dir "${V2}" \
  --out-dir "${RUNS}/exp08_3b_atlas_lam01" \
  --cal-tokens 40000 --val-limit 48 --eval-gen-limit 60 \
  --chunk-size 6 --ridge-lambda 0.1 --max-new-tokens 384

echo "=== [2/2] Exp-08 Qwen2.5-1.5B Full 28-Layer Atlas (ridge_lambda=0.1) ==="
"${PY}" -u -m src.analysis.exp08_full_atlas \
  --model-dir "${REMOTE_ROOT}/models/Qwen2.5-1.5B-Instruct" \
  --v2-dir "${V2}" \
  --out-dir "${RUNS}/exp08_1p5b_atlas_lam01" \
  --cal-tokens 40000 --val-limit 48 --eval-gen-limit 60 \
  --chunk-size 7 --ridge-lambda 0.1 --max-new-tokens 384

echo "=== ALL EXP-08 DONE ==="
