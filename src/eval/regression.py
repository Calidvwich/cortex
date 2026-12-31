"""Lightweight regression checks: JSON schema compliance, KL divergence, and PPL helpers."""

from __future__ import annotations

import json
import math
import re
from typing import Any, Dict, Iterable, Optional, Tuple


_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def extract_json_object(text: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Parse a strict JSON object or a fenced ```json``` block from model output."""
    stripped = text.strip()
    candidates = [stripped]
    match = _JSON_BLOCK_RE.search(stripped)
    if match:
        candidates.insert(0, match.group(1).strip())

    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj, None
        except json.JSONDecodeError:
            continue
    return None, "Failed to parse a valid JSON object"


def validate_required_keys(text: str, required_keys: Iterable[str]) -> Tuple[bool, Optional[Dict[str, Any]], str]:
    obj, err = extract_json_object(text)
    if err or obj is None:
        return False, None, err or "Invalid JSON"
    missing = [k for k in required_keys if k not in obj]
    if missing:
        return False, obj, f"Missing required keys: {missing}"
    return True, obj, "ok"


def compute_logits_kl(ref_logits, cand_logits) -> float:
    """Compute mean token-level KL(P_ref || P_cand) over [..., vocab] tensors."""
    import torch.nn.functional as F

    p_ref = F.softmax(ref_logits.float(), dim=-1)
    log_p_ref = F.log_softmax(ref_logits.float(), dim=-1)
    log_p_cand = F.log_softmax(cand_logits.float(), dim=-1)
    kl = (p_ref * (log_p_ref - log_p_cand)).sum(dim=-1)
    return float(kl.mean().item())


def nll_to_ppl(mean_nll: float) -> float:
    return math.exp(min(mean_nll, 50.0))
