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

echo "=================================================================="
echo "=== [1/3] Route 2A: Inspect Exp-08 3B Per-Layer Schedules ==="
echo "=================================================================="
"${PY}" - <<'PY'
import json
from pathlib import Path

p = Path("/opt/data/private/cortex_workspace/runs/exp08_3b_atlas_lam01/exp08_summary.json")
if not p.exists():
    print("WARNING: exp08_summary.json not found at", p)
else:
    d = json.load(p.open("r", encoding="utf-8"))
    print("A0 Val:", d.get("a0_val"))
    print("A0 Held-out:", d.get("a0_heldout_score"))
    for k, v in d.get("joint_schedules", {}).items():
        if k.startswith("global_"):
            active = {int(l): r for l, r in v["schedule"].items() if float(r) > 0}
            print(f"\n[{k}] active={len(active)} layers | metrics={v['metrics']}")
            print("  schedule:", active)
PY

echo ""
echo "=================================================================="
echo "=== [2/3] Route 2B: Exp-08 Qwen2.5-1.5B Full 28-Layer Atlas ==="
echo "=================================================================="
if [ -f "${RUNS}/exp08_1p5b_atlas_lam01/exp08_joint_schedules.csv" ]; then
  echo "[skip] exp08_1p5b_atlas_lam01 already completed."
else
  "${PY}" -u -m src.analysis.exp08_full_atlas \
    --model-dir "${REMOTE_ROOT}/models/Qwen2.5-1.5B-Instruct" \
    --v2-dir "${V2}" \
    --out-dir "${RUNS}/exp08_1p5b_atlas_lam01" \
    --cal-tokens 40000 --val-limit 48 --eval-gen-limit 60 \
    --chunk-size 7 --ridge-lambda 0.1 --max-new-tokens 384
fi

echo ""
echo "=================================================================="
echo "=== [3/3] Route 1: Exp-09A Sequential Ridge + Physical Export ==="
echo "=================================================================="
"${PY}" -u -m src.analysis.exp09_seq_export \
  --model-dir "${REMOTE_ROOT}/models/Qwen2.5-3B-Instruct" \
  --exp08-summary "${RUNS}/exp08_3b_atlas_lam01/exp08_summary.json" \
  --v2-dir "${V2}" \
  --out-dir "${RUNS}/exp09_3b_seq_export_v1" \
  --targets 20,30,40 \
  --export-targets 20,30 \
  --cal-tokens 40000 --val-limit 48 --eval-gen-limit 60 \
  --ridge-lambda 0.1 --max-new-tokens 384

echo ""
echo "=== ALL ROUTE 2 + EXP-09A DONE ==="
