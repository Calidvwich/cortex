#!/usr/bin/env bash
set -euo pipefail

# Unattended Overnight Suite (NYE 2026 -> 2027)
# Runs all stages sequentially, persisting every CSV/JSON after each stage.
# Safe to run under nohup; individual stage failures are logged without losing prior outputs.

export REMOTE_ROOT="${REMOTE_ROOT:-/opt/data/private/cortex_workspace}"
PROJECT_ROOT="${PROJECT_ROOT:-${REMOTE_ROOT}/project}"
PY="${PYTHON_BIN:-${REMOTE_ROOT}/venv_cortex/bin/python}"
V2_DIR="${REMOTE_ROOT}/data/v2_splits"
RUNS_DIR="${REMOTE_ROOT}/runs"
STAMP="${OVERNIGHT_STAMP:-ny2027}"

cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export RUNS_ROOT="${RUNS_DIR}"
export V2_SPLITS_DIR="${V2_DIR}"
export PYTHONUNBUFFERED=1

echo "============================================================"
echo "[overnight] Started at $(date)"
nvidia-smi --query-gpu=uuid,name,memory.total,memory.free --format=csv
echo "============================================================"

# Stage 1: Ensure V2 datasets are frozen via ModelScope
if [[ ! -f "${V2_DIR}/manifest.json" ]]; then
  echo "[Stage 1/5] Preparing V2 datasets from ModelScope..."
  "${PY}" -m pip install -q addict simplejson sortedcontainers
  bash scripts/remote/remote_prepare_v2.sh
else
  echo "[Stage 1/5] V2 splits already exist at ${V2_DIR}/manifest.json (skipping download)"
fi

# Stage 2: Exp-07 Part 1 (3k -> 60k nested sample curve on L06, L21, L22, L21+22)
echo "[Stage 2/5] Running Exp-07 sample_curve..."
RUN_NAME="exp07_3b_curve_${STAMP}" bash scripts/remote/remote_run_exp07.sh --part sample_curve --force

# Stage 3: Exp-07 Part 2 (lambda & damp sweep at 60k on L21@35%)
echo "[Stage 3/5] Running Exp-07 lambda_sweep..."
RUN_NAME="exp07_3b_sweep_${STAMP}" bash scripts/remote/remote_run_exp07.sh --part lambda_sweep --force

# Stage 4: Exp-08 Full 36-Layer Streaming Atlas + Greedy Global Schedules + Held-out Free-Gen (Qwen2.5-3B)
echo "[Stage 4/5] Running Exp-08 Full 36-Layer Atlas & Joint Global Schedules (3B)..."
"${PY}" -u -m src.analysis.exp08_full_atlas \
  --model-dir "${REMOTE_ROOT}/models/Qwen2.5-3B-Instruct" \
  --v2-dir "${V2_DIR}" \
  --out-dir "${RUNS_DIR}/exp08_3b_atlas_${STAMP}" \
  --cal-tokens 40000 \
  --val-limit 48 \
  --eval-gen-limit 60 \
  --chunk-size 6 \
  --max-new-tokens 384

# Stage 5: Exp-08 Cross-Scale Comparison on Qwen2.5-1.5B (28-Layer Atlas + Joint Global Schedules)
if [[ -d "${REMOTE_ROOT}/models/Qwen2.5-1.5B-Instruct" ]]; then
  echo "[Stage 5/5] Running Exp-08 Full 28-Layer Atlas (1.5B cross-scale control)..."
  "${PY}" -u -m src.analysis.exp08_full_atlas \
    --model-dir "${REMOTE_ROOT}/models/Qwen2.5-1.5B-Instruct" \
    --v2-dir "${V2_DIR}" \
    --out-dir "${RUNS_DIR}/exp08_1p5b_atlas_${STAMP}" \
    --cal-tokens 40000 \
    --val-limit 48 \
    --eval-gen-limit 60 \
    --chunk-size 7 \
    --max-new-tokens 384
fi

echo "============================================================"
echo "[overnight] ALL STAGES COMPLETED at $(date)"
echo "============================================================"
