"""Phase 1: Qwen2.5 parameter redundancy & 4-domain SwiGLU neuron activation probe.

Designed to run on PlatforMax remote GPUs (e.g. >=16GB VRAM) and export compact
diagnostic artifacts (summary.json, layer_redundancy.csv, neuron_domain_profile.npz)
that can be inspected locally on Windows.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import yaml


def _resolve_dtype(name: str):
    import torch

    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    key = name.lower()
    if key not in mapping:
        raise ValueError(f"Unsupported dtype: {name}")
    return mapping[key]


def _svd_energy_ranks(weight_2d, thresholds: List[float]) -> Dict[str, int]:
    import torch

    w = weight_2d.detach().float()
    s = torch.linalg.svdvals(w)
    energy = torch.cumsum(s * s, dim=0)
    total = float(energy[-1].item()) + 1e-12
    ratio = energy / total
    ranks: Dict[str, int] = {"full_rank": int(s.numel())}
    for th in thresholds:
        idx = int(torch.searchsorted(ratio, torch.tensor(th, device=ratio.device)).item()) + 1
        ranks[f"r{int(round(th * 100))}"] = min(idx, int(s.numel()))
    return ranks


def run_probe(config: Dict[str, Any], model_dir: str | None, run_name: str | None, force: bool = False) -> Path:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_path = model_dir or os.environ.get("MODEL_DIR") or config["model"]["path"]
    exp_name = run_name or os.environ.get("RUN_NAME") or config["experiment"]["name"]
    out_root = Path(os.environ.get("RUNS_ROOT") or config["output"]["root_dir"])
    out_dir = out_root / exp_name

    if out_dir.exists() and any(out_dir.iterdir()) and not force:
        raise RuntimeError(f"Output directory is non-empty: {out_dir}. Use a new RUN_NAME or --force.")
    out_dir.mkdir(parents=True, exist_ok=True)

    probes_path = Path(config["probes"]["path"])
    with probes_path.open("r", encoding="utf-8") as f:
        domain_probes: Dict[str, List[str]] = json.load(f)

    dtype = _resolve_dtype(config["model"].get("dtype", "bfloat16"))
    max_length = int(config["probes"].get("max_length", 512))
    act_threshold = float(config["analysis"].get("activation_threshold", 0.05))
    svd_stride = int(config["analysis"].get("svd_layer_stride", 1))
    svd_thresholds = [float(x) for x in config["analysis"].get("svd_energy_thresholds", [0.90, 0.95, 0.99])]

    t0 = time.time()
    print(f"[phase1] Loading tokenizer & model from: {model_path}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=bool(config["model"].get("trust_remote_code", False)))
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        device_map=config["model"].get("device_map", "auto"),
        trust_remote_code=bool(config["model"].get("trust_remote_code", False)),
    )
    model.eval()

    layers = model.model.layers
    num_layers = len(layers)
    d_ff = int(layers[0].mlp.down_proj.in_features)
    domains = list(domain_probes.keys())
    num_domains = len(domains)

    # Accumulators
    layer_cos_sum = np.zeros(num_layers, dtype=np.float64)
    layer_rel_delta_sum = np.zeros(num_layers, dtype=np.float64)
    layer_token_count = np.zeros(num_layers, dtype=np.int64)

    neuron_abs_sum = np.zeros((num_domains, num_layers, d_ff), dtype=np.float64)
    neuron_active_cnt = np.zeros((num_domains, num_layers, d_ff), dtype=np.int64)
    domain_token_count = np.zeros(num_domains, dtype=np.int64)

    current_domain_idx = [0]
    handles = []

    def make_layer_hook(layer_idx: int):
        def hook(_module, inputs, output):
            h_in = inputs[0]
            h_out = output[0] if isinstance(output, tuple) else output
            x = h_in.detach().float().reshape(-1, h_in.shape[-1])
            y = h_out.detach().float().reshape(-1, h_out.shape[-1])
            cos = F.cosine_similarity(x, y, dim=-1)
            rel = (y - x).norm(dim=-1) / (x.norm(dim=-1) + 1e-8)
            layer_cos_sum[layer_idx] += float(cos.sum().item())
            layer_rel_delta_sum[layer_idx] += float(rel.sum().item())
            layer_token_count[layer_idx] += int(x.shape[0])

        return hook

    def make_ffn_hook(layer_idx: int):
        def hook(_module, inputs):
            # Input to down_proj is exact post-SwiGLU activation: silu(gate(x)) * up(x)
            act = inputs[0].detach().float().abs().reshape(-1, d_ff)
            d_idx = current_domain_idx[0]
            neuron_abs_sum[d_idx, layer_idx] += act.sum(dim=0).cpu().numpy()
            neuron_active_cnt[d_idx, layer_idx] += (act > act_threshold).sum(dim=0).cpu().numpy()
            if layer_idx == 0:
                domain_token_count[d_idx] += int(act.shape[0])

        return hook

    for idx, layer in enumerate(layers):
        handles.append(layer.register_forward_hook(make_layer_hook(idx)))
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(make_ffn_hook(idx)))

    try:
        device = next(model.parameters()).device
        with torch.no_grad():
            for d_idx, domain in enumerate(domains):
                current_domain_idx[0] = d_idx
                prompts = domain_probes[domain]
                print(f"[phase1] Probing domain '{domain}' ({len(prompts)} prompts)...", flush=True)
                for prompt in prompts:
                    encoded = tokenizer(
                        prompt,
                        return_tensors="pt",
                        truncation=True,
                        max_length=max_length,
                    )
                    encoded = {k: v.to(device) for k, v in encoded.items()}
                    _ = model(**encoded, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    # Aggregate neuron profiles
    denom = np.maximum(domain_token_count[:, None, None], 1)
    mean_abs_act = (neuron_abs_sum / denom).astype(np.float32)
    active_rate = (neuron_active_cnt / denom).astype(np.float32)

    # Classify neurons across domains (threshold: active_rate >= 0.10 in a domain)
    domain_hit = active_rate >= 0.10  # [D, L, d_ff]
    hit_count = domain_hit.sum(axis=0)  # [L, d_ff]
    dead_ratio = float((hit_count == 0).mean())
    shared_all_ratio = float((hit_count == num_domains).mean())
    specialist_single_ratio = float((hit_count == 1).mean())

    # SVD spectral analysis on sampled layers
    layer_rows = []
    for idx in range(num_layers):
        toks = max(int(layer_token_count[idx]), 1)
        row: Dict[str, Any] = {
            "layer": idx,
            "mean_io_cosine": round(float(layer_cos_sum[idx] / toks), 6),
            "mean_rel_residual_norm": round(float(layer_rel_delta_sum[idx] / toks), 6),
            "ffn_dead_ratio": round(float((hit_count[idx] == 0).mean()), 6),
            "ffn_shared_all_ratio": round(float((hit_count[idx] == num_domains).mean()), 6),
            "ffn_single_domain_ratio": round(float((hit_count[idx] == 1).mean()), 6),
        }
        if svd_stride > 0 and (idx % svd_stride == 0):
            down_ranks = _svd_energy_ranks(layers[idx].mlp.down_proj.weight, svd_thresholds)
            for k, v in down_ranks.items():
                row[f"down_proj_{k}"] = v
        layer_rows.append(row)

    # Save CSV
    csv_path = out_dir / "layer_redundancy.csv"
    fieldnames = list(layer_rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(layer_rows)

    # Save NPZ for offline neuron clustering / carving
    if config["output"].get("save_neuron_profile_npz", True):
        np.savez_compressed(
            out_dir / "neuron_domain_profile.npz",
            domains=np.array(domains),
            domain_token_count=domain_token_count,
            mean_abs_act=mean_abs_act,
            active_rate=active_rate,
        )

    # Save resolved config & summary
    resolved_cfg = dict(config)
    resolved_cfg["resolved_model_path"] = model_path
    resolved_cfg["resolved_run_name"] = exp_name
    with (out_dir / "resolved_config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(resolved_cfg, f, allow_unicode=True, sort_keys=False)

    summary = {
        "run_name": exp_name,
        "model_path": model_path,
        "num_layers": num_layers,
        "ffn_intermediate_size": d_ff,
        "domains": domains,
        "domain_token_counts": {d: int(c) for d, c in zip(domains, domain_token_count)},
        "global_ffn_dead_ratio": round(dead_ratio, 6),
        "global_ffn_shared_all_ratio": round(shared_all_ratio, 6),
        "global_ffn_single_domain_ratio": round(specialist_single_ratio, 6),
        "top5_highest_cosine_layers": [
            r["layer"] for r in sorted(layer_rows, key=lambda x: x["mean_io_cosine"], reverse=True)[:5]
        ],
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[phase1] Done in {summary['elapsed_sec']}s -> {out_dir}", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 Qwen2.5 redundancy & domain neuron probe")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument("--model-dir", default=None, help="Override model directory")
    parser.add_argument("--run-name", default=None, help="Override output run name")
    parser.add_argument("--force", action="store_true", help="Allow writing into an existing non-empty run dir")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    run_probe(cfg, model_dir=args.model_dir, run_name=args.run_name, force=args.force)


if __name__ == "__main__":
    main()
