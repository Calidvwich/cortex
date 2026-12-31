#!/usr/bin/env bash
set -euo pipefail

REMOTE_ROOT="${REMOTE_ROOT:-/opt/data/private}"
PROJECT_ROOT="${PROJECT_ROOT:-${REMOTE_ROOT}/project}"
PYDEPS_DIR="${PYDEPS_DIR:-${REMOTE_ROOT}/pydeps}"
MODEL_DIR="${MODEL_DIR:-${REMOTE_ROOT}/models/Qwen2.5-1.5B-Instruct}"

PY="${PYTHON_BIN:-/opt/conda/bin/python}"
if [[ ! -x "${PY}" ]]; then
  PY="$(command -v python3)"
fi

cd "${PROJECT_ROOT}"
export PYTHONUNBUFFERED=1
if [[ -d "${PYDEPS_DIR}" ]]; then
  export PYTHONPATH="${PYDEPS_DIR}:${PROJECT_ROOT}:${PYTHONPATH:-}"
else
  export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
fi

echo "=== [1/3] Host & GPU Check ==="
hostname
nvidia-smi --query-gpu=uuid,name,memory.total,memory.free --format=csv

echo "=== [2/3] Python & Package Check ==="
"${PY}" - <<'PY'
import sys, torch, transformers, yaml, numpy
print("python:", sys.executable, sys.version.split()[0], flush=True)
print("torch:", torch.__version__, "cuda:", torch.version.cuda, "available:", torch.cuda.is_available(), flush=True)
print("transformers:", transformers.__version__, "numpy:", numpy.__version__, flush=True)
if not torch.cuda.is_available():
    raise SystemExit("CUDA GPU is not available inside this task")
print("gpu:", torch.cuda.get_device_name(0), flush=True)
PY

echo "=== [3/3] Model Load & SwiGLU Hook Smoke Test ==="
if [[ ! -d "${MODEL_DIR}" ]]; then
  echo "Model directory not found: ${MODEL_DIR}" >&2
  echo "Set MODEL_DIR=/opt/data/private/models/<your-qwen-dir> and retry." >&2
  exit 2
fi

MODEL_DIR="${MODEL_DIR}" "${PY}" - <<'PY'
import os, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_dir = os.environ["MODEL_DIR"]
tok = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16, device_map="auto")
model.eval()

captured = {}
def hook(_m, inputs):
    captured["shape"] = tuple(inputs[0].shape)

handle = model.model.layers[0].mlp.down_proj.register_forward_pre_hook(hook)
try:
    batch = tok("Solve x + 2 = 5 in Python.", return_tensors="pt")
    device = next(model.parameters()).device
    batch = {k: v.to(device) for k, v in batch.items()}
    with torch.no_grad():
        out = model(**batch, use_cache=False)
    print("layers:", len(model.model.layers), "logits_shape:", tuple(out.logits.shape), flush=True)
    print("layer0_swiglu_act_shape:", captured.get("shape"), flush=True)
finally:
    handle.remove()

print("SMOKE TEST PASSED", flush=True)
PY
