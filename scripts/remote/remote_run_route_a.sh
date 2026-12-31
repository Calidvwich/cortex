#!/usr/bin/env bash
set -euo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/opt/data/private}"
PROJECT_ROOT="${PROJECT_ROOT:-${REMOTE_ROOT}/project}"
PYDEPS_DIR="${PYDEPS_DIR:-${REMOTE_ROOT}/pydeps}"
MODEL_DIR="${MODEL_DIR:-${REMOTE_ROOT}/models/Qwen2.5-3B-Instruct}"
CONFIG_PATH="${CONFIG_PATH:-${PROJECT_ROOT}/configs/route_a_shallow_ablation_3b.yaml}"
RUN_NAME="${RUN_NAME:-route_a_qwen25_3b_l1_4_$(date +%Y%m%d_%H%M%S)}"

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

exec "${PY}" -m src.analysis.shallow_ablation_eval \
  --config "${CONFIG_PATH}" \
  --model-dir "${MODEL_DIR}" \
  --run-name "${RUN_NAME}"
