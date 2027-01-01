"""Physical heterogeneous-width SwiGLU FFN exporter & loader for Qwen2.5 models.

Unlike zero-masking simulations (which keep dense (d_ff, d_model) tensors in memory),
this module physically slices each layer's gate_proj, up_proj, and down_proj to its
own per-layer width k_l, writes a compact safetensors checkpoint plus a lightweight
`cortex_hetero_ffn.json` manifest, and reloads it directly onto CPU/GPU with zero
monkey-patching of Qwen2MLP.forward.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


HETERO_MANIFEST_NAME = "cortex_hetero_ffn.json"


def compute_ffn_param_stats(
    num_layers: int,
    d_model: int,
    orig_d_ff: int,
    per_layer_d_ff: Dict[int, int],
) -> Dict[str, Any]:
    """Compute exact FFN parameter counts and theoretical BF16 memory savings."""
    orig_ffn = int(num_layers) * 3 * int(d_model) * int(orig_d_ff)
    new_ffn = sum(3 * int(d_model) * int(per_layer_d_ff.get(l, orig_d_ff)) for l in range(num_layers))
    saved_params = orig_ffn - new_ffn
    return {
        "orig_ffn_params": orig_ffn,
        "exported_ffn_params": new_ffn,
        "saved_ffn_params": saved_params,
        "ffn_reduction_pct": round(saved_params / max(orig_ffn, 1) * 100.0, 4),
        "saved_bf16_mib": round(saved_params * 2 / (1024 * 1024), 2),
    }


def apply_hetero_ffn_slice(
    model: Any,
    keep_indices_by_layer: Dict[int, Sequence[int]],
    calibrated_down_by_layer: Optional[Dict[int, Any]] = None,
) -> Dict[str, Any]:
    """In-place physically slice MLP projections to per-layer widths k_l.

    Args:
        model: Qwen2ForCausalLM-like model with `model.model.layers[l].mlp.{gate,up,down}_proj`.
        keep_indices_by_layer: Mapping `layer_idx -> sorted kept channel indices`.
        calibrated_down_by_layer: Optional mapping `layer_idx -> Tensor(d_model, k_l)`
            holding ridge-calibrated down_proj weights for kept channels.
    """
    import torch
    import torch.nn as nn

    layers = model.model.layers
    num_layers = len(layers)
    d_model = int(model.config.hidden_size)
    orig_d_ff = int(model.config.intermediate_size)
    per_layer_d_ff: Dict[int, int] = {}

    with torch.no_grad():
        for l in range(num_layers):
            mlp = layers[l].mlp
            if l not in keep_indices_by_layer:
                per_layer_d_ff[l] = int(mlp.down_proj.in_features)
                continue

            keep = sorted(int(i) for i in keep_indices_by_layer[l])
            k_l = len(keep)
            if k_l <= 0:
                raise ValueError(f"Layer {l} kept channel count must be > 0, got {k_l}")

            idx_t = torch.tensor(keep, dtype=torch.long, device=mlp.gate_proj.weight.device)
            dtype = mlp.gate_proj.weight.dtype
            device = mlp.gate_proj.weight.device

            new_gate = nn.Linear(d_model, k_l, bias=mlp.gate_proj.bias is not None, device=device, dtype=dtype)
            new_up = nn.Linear(d_model, k_l, bias=mlp.up_proj.bias is not None, device=device, dtype=dtype)
            new_down = nn.Linear(k_l, d_model, bias=mlp.down_proj.bias is not None, device=device, dtype=dtype)

            new_gate.weight.copy_(mlp.gate_proj.weight.index_select(0, idx_t))
            new_up.weight.copy_(mlp.up_proj.weight.index_select(0, idx_t))
            if calibrated_down_by_layer is not None and l in calibrated_down_by_layer:
                w_cal = calibrated_down_by_layer[l]
                if tuple(w_cal.shape) != (d_model, k_l):
                    raise ValueError(
                        f"Layer {l} calibrated_down shape {tuple(w_cal.shape)} != expected {(d_model, k_l)}"
                    )
                new_down.weight.copy_(w_cal.to(device=device, dtype=dtype))
            else:
                new_down.weight.copy_(mlp.down_proj.weight.index_select(1, idx_t))

            if mlp.gate_proj.bias is not None:
                new_gate.bias.copy_(mlp.gate_proj.bias.index_select(0, idx_t))
            if mlp.up_proj.bias is not None:
                new_up.bias.copy_(mlp.up_proj.bias.index_select(0, idx_t))
            if mlp.down_proj.bias is not None:
                new_down.bias.copy_(mlp.down_proj.bias)

            mlp.gate_proj = new_gate
            mlp.up_proj = new_up
            mlp.down_proj = new_down
            per_layer_d_ff[l] = k_l

    stats = compute_ffn_param_stats(num_layers, d_model, orig_d_ff, per_layer_d_ff)
    stats["per_layer_intermediate_size"] = {str(l): per_layer_d_ff[l] for l in range(num_layers)}
    stats["total_params_exported"] = int(sum(p.numel() for p in model.parameters()))
    return stats


def save_hetero_qwen2(
    model: Any,
    tokenizer: Any,
    out_dir: Path,
    *,
    per_layer_intermediate_size: Dict[str, int],
    schedule: Optional[Dict[str, float]] = None,
    keep_indices_by_layer: Optional[Dict[int, Sequence[int]]] = None,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Save a physically sliced heterogeneous-FFN Qwen2 model to disk."""
    import torch

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model.config.save_pretrained(str(out_dir))
    if tokenizer is not None:
        tokenizer.save_pretrained(str(out_dir))

    raw_sd = model.state_dict()
    tied_lm_head = False
    if (
        getattr(model.config, "tie_word_embeddings", False)
        and "lm_head.weight" in raw_sd
        and "model.embed_tokens.weight" in raw_sd
        and raw_sd["lm_head.weight"].data_ptr() == raw_sd["model.embed_tokens.weight"].data_ptr()
    ):
        tied_lm_head = True

    save_sd = {}
    for k, v in raw_sd.items():
        if tied_lm_head and k == "lm_head.weight":
            continue
        save_sd[k] = v.detach().cpu().contiguous()

    weights_format = "safetensors"
    weights_file = out_dir / "model.safetensors"
    try:
        from safetensors.torch import save_file

        save_file(save_sd, str(weights_file))
    except ImportError:
        weights_format = "pt"
        weights_file = out_dir / "pytorch_model.bin"
        torch.save(save_sd, str(weights_file))

    disk_bytes = weights_file.stat().st_size
    manifest: Dict[str, Any] = {
        "format": "cortex_hetero_ffn_v1",
        "weights_file": weights_file.name,
        "weights_format": weights_format,
        "tied_lm_head": tied_lm_head,
        "orig_intermediate_size": int(model.config.intermediate_size),
        "per_layer_intermediate_size": {str(k): int(v) for k, v in per_layer_intermediate_size.items()},
        "schedule": {str(k): float(v) for k, v in (schedule or {}).items()},
        "weights_disk_mib": round(disk_bytes / (1024 * 1024), 2),
        "extra_meta": extra_meta or {},
    }
    if keep_indices_by_layer is not None:
        manifest["kept_counts"] = {str(k): len(v) for k, v in keep_indices_by_layer.items()}

    with (out_dir / HETERO_MANIFEST_NAME).open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    return manifest


def load_hetero_qwen2(
    model_dir: Path,
    *,
    device: str = "cpu",
    torch_dtype: Optional[Any] = None,
) -> Any:
    """Reload a physically sliced heterogeneous-FFN Qwen2 model with zero dense overhead."""
    import torch
    import torch.nn as nn
    from transformers import AutoConfig, AutoModelForCausalLM

    model_dir = Path(model_dir)
    manifest_path = model_dir / HETERO_MANIFEST_NAME
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing {HETERO_MANIFEST_NAME} in {model_dir}")

    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    config = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=False)
    per_layer = {int(k): int(v) for k, v in manifest["per_layer_intermediate_size"].items()}
    d_model = int(config.hidden_size)

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config)
        for l, layer in enumerate(model.model.layers):
            k_l = per_layer.get(l, int(config.intermediate_size))
            if k_l != int(layer.mlp.down_proj.in_features):
                has_gate_b = layer.mlp.gate_proj.bias is not None
                has_up_b = layer.mlp.up_proj.bias is not None
                has_down_b = layer.mlp.down_proj.bias is not None
                layer.mlp.gate_proj = nn.Linear(d_model, k_l, bias=has_gate_b, device="meta")
                layer.mlp.up_proj = nn.Linear(d_model, k_l, bias=has_up_b, device="meta")
                layer.mlp.down_proj = nn.Linear(k_l, d_model, bias=has_down_b, device="meta")

    weights_path = model_dir / manifest["weights_file"]
    if manifest.get("weights_format") == "safetensors":
        from safetensors.torch import load_file

        sd = load_file(str(weights_path), device="cpu")
    else:
        sd = torch.load(str(weights_path), map_location="cpu", weights_only=True)

    if torch_dtype is not None:
        sd = {k: v.to(dtype=torch_dtype) for k, v in sd.items()}

    missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
    allowed_missing = {"lm_head.weight"} if manifest.get("tied_lm_head", False) else set()
    real_missing = [k for k in missing if k not in allowed_missing]
    if real_missing or unexpected:
        raise RuntimeError(f"Hetero checkpoint key mismatch: missing={real_missing}, unexpected={unexpected}")

    if manifest.get("tied_lm_head", False):
        model.tie_weights()

    # Re-materialize non-persistent RoPE buffers (e.g. inv_freq) created on meta device
    if hasattr(model, "model") and hasattr(model.model, "rotary_emb"):
        rotary_cls = type(model.model.rotary_emb)
        try:
            model.model.rotary_emb = rotary_cls(config=config)
        except TypeError:
            model.model.rotary_emb = rotary_cls(config)

    model.to(device=device)
    model.eval()
    return model
