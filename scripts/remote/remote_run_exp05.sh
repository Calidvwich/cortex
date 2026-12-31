#!/usr/bin/env bash
set -euo pipefail

root="${REMOTE_ROOT:-/opt/data/private/cortex_workspace}"
cd "${PROJECT_ROOT:-$(dirname "$0")/../..}"
export PYTHONPATH="$PWD:${PYDEPS_DIR:-$root/pydeps}:${PYTHONPATH:-}"
export RUNS_ROOT="${RUNS_ROOT:-$root/runs}"
py="${PYTHON_BIN:-$root/venv_cortex/bin/python}"
if [[ ! -x "$py" && -z "${PYTHON_BIN:-}" ]]; then py=python3; fi

exec "$py" -u -m src.analysis.exp05 \
  --config "${CONFIG_PATH:-configs/exp05_3b.yaml}" \
  --model-dir "${MODEL_DIR:-$root/models/Qwen2.5-3B-Instruct}" \
  --run-name "${RUN_NAME:-exp05_3b_$(date +%Y%m%d_%H%M%S)}" "$@"
