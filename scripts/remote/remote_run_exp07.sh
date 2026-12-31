#!/usr/bin/env bash
set -euo pipefail

root="${REMOTE_ROOT:-/opt/data/private/cortex_workspace}"
cd "${PROJECT_ROOT:-$(dirname "$0")/../..}"
export PYTHONPATH="$PWD:${PYDEPS_DIR:-$root/pydeps}:${PYTHONPATH:-}"
export RUNS_ROOT="${RUNS_ROOT:-$root/runs}"
export V2_SPLITS_DIR="${V2_SPLITS_DIR:-$root/data/v2_splits}"
py="${PYTHON_BIN:-$root/venv_cortex/bin/python}"
if [[ ! -x "$py" && -z "${PYTHON_BIN:-}" ]]; then py=python3; fi

exec "$py" -u -m src.analysis.exp07_fullrank \
  --config "${CONFIG_PATH:-configs/exp07_fullrank_3b.yaml}" \
  --model-dir "${MODEL_DIR:-$root/models/Qwen2.5-3B-Instruct}" \
  --run-name "${RUN_NAME:-exp07_fullrank_3b_$(date +%Y%m%d_%H%M%S)}" "$@"
