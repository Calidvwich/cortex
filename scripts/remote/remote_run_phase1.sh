#!/usr/bin/env bash
set -euo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/opt/data/private}"
PROJECT_ROOT="${PROJECT_ROOT:-${REMOTE_ROOT}/project}"
PYDEPS_DIR="${PYDEPS_DIR:-${REMOTE_ROOT}/pydeps}"
MODEL_DIR="${MODEL_DIR:-${REMOTE_ROOT}/models/Qwen2.5-1.5B-Instruct}"
CONFIG_PATH="${CONFIG_PATH:-${PROJECT_ROOT}/configs/phase1_redundancy_qwen25.yaml}"
RUN_NAME="${RUN_NAME:-phase1_qwen25_probe_$(date +%Y%m%d_%H%M%S)}"

PY="${PYTHON_BIN:-/opt/conda/bin/python}"
if [[ ! -x "${PY}" ]]; then
  PY="$(command -v python3)"
fi

cd "${PROJECT_ROOT}"
export PYTHONUNBUFFERED=1
export RUNS_ROOT="${RUNS_ROOT:-${REMOTE_ROOT}/runs}"
if [[ -d "${PYDEPS_DIR}" ]]; then
  export PYTHONPATH="${PYDEPS_DIR}:${PROJECT_ROOT}:${PYTHONPATH:-}"
else
  export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
fi

nvidia-smi --query-gpu=uuid,name,memory.total,memory.free --format=csv

exec "${PY}" -m src.analysis.redundancy_probe \
  --config "${CONFIG_PATH}" \
  --model-dir "${MODEL_DIR}" \
  --run-name "${RUN_NAME}"
