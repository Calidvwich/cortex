"""Phase 1 / 1.5: Scale-invariant Qwen2.5 parameter redundancy & multi-domain SwiGLU probe.

Upgrades over v1:
- Scale-invariant SwiGLU neuron output contribution: c_i(x) = |a_i(x)| * ||W_down[:, i]||_2
  (invariant to W_up' = c * W_up, W_down' = (1/c) * W_down reparameterization).
- Threshold-free effective neuron counts (k90 / k95 / k99) by cumulative contribution energy.
- Conditional cross-domain sharing ratio R_shared = R_shared_all / (1 - R_dead).
- Extensible multi-domain probe loader (single JSON or directory of domain JSON files).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List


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


def load_domain_probes(probes_path: Path) -> Dict[str, List[str]]:
    """Load domain prompts from a JSON file or a directory of per-domain JSON files."""
    if probes_path.is_file():
        with probes_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError(f"Expected dict of domain->prompts in {probes_path}")
        return {str(k): [str(x) for x in v] for k, v in data.items()}

    if probes_path.is_dir():
        merged: Dict[str, List[str]] = {}
        for jf in sorted(probes_path.glob("*.json")):
            with jf.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                for k, v in data.items():
                    key = str(k)
                    merged.setdefault(key, []).extend(str(x) for x in v)
        if not merged:
            raise ValueError(f"No valid domain probe JSONs found in {probes_path}")
        return merged

    raise FileNotFoundError(f"Probes path not found: {probes_path}")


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


def effective_energy_counts(scores_1d: Iterable[float], thresholds: List[float]) -> Dict[str, int]:
    """Number of top channels needed to cover given fractions of total contribution energy."""
    vals = sorted((max(float(v), 0.0) for v in scores_1d), reverse=True)
    total = sum(vals)
    if total <= 1e-12:
        return {f"k{int(round(th * 100))}": 0 for th in thresholds}
    out: Dict[str, int] = {}
    targets = sorted((th, f"k{int(round(th * 100))}") for th in thresholds)
    running = 0.0
    t_idx = 0
    for i, v in enumerate(vals, start=1):
        running += v
        frac = running / total
        while t_idx < len(targets) and frac >= targets[t_idx][0]:
            out[targets[t_idx][1]] = i
            t_idx += 1
    while t_idx < len(targets):
        out[targets[t_idx][1]] = len(vals)
        t_idx += 1
    return out


def compute_conditional_sharing(dead_ratio: float, shared_all_ratio: float) -> float:
    active_mass = 1.0 - dead_ratio
    if active_mass <= 1e-12:
        return 0.0
    return float(shared_all_ratio / active_mass)


def run_probe(config: Dict[str, Any], model_dir: str | None, run_name: str | None, force: bool = False) -> Path:
    import numpy as np
    import torch
    import torch.nn.functional as F
    import yaml
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_path = model_dir or os.environ.get("MODEL_DIR") or config["model"]["path"]
    exp_name = run_name or os.environ.get("RUN_NAME") or config["experiment"]["name"]
    out_root = Path(os.environ.get("RUNS_ROOT") or config["output"]["root_dir"])
    out_dir = out_root / exp_name

    if out_dir.exists() and any(out_dir.iterdir()) and not force:
        raise RuntimeError(f"Output directory is non-empty: {out_dir}. Use a new RUN_NAME or --force.")
    out_dir.mkdir(parents=True, exist_ok=True)

    probes_path = Path(config["probes"]["path"])
    domain_probes = load_domain_probes(probes_path)

    dtype = _resolve_dtype(config["model"].get("dtype", "bfloat16"))
    max_length = int(config["probes"].get("max_length", 512))
    act_threshold = float(config["analysis"].get("activation_threshold", 0.05))
    contrib_rel_threshold = float(config["analysis"].get("contrib_rel_threshold", 1e-3))
    svd_stride = int(config["analysis"].get("svd_layer_stride", 1))
    svd_thresholds = [float(x) for x in config["analysis"].get("svd_energy_thresholds", [0.90, 0.95, 0.99])]

    t0 = time.time()
    print(f"[phase1] Loading tokenizer & model from: {model_path}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=bool(config["model"].get("trust_remote_code", False)),
    )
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

    # Precompute ||W_down[:, i]||_2 for each layer (on same device as weight)
    down_col_norms = []
    down_col_norm_stats = []
    for idx, layer in enumerate(layers):
        # down_proj.weight has shape [hidden_size, d_ff]
        col_norm = layer.mlp.down_proj.weight.detach().float().norm(dim=0)  # [d_ff]
        down_col_norms.append(col_norm)
        cn_np = col_norm.cpu().numpy()
        down_col_norm_stats.append(
            {
                "mean": float(cn_np.mean()),
                "median": float(np.median(cn_np)),
                "p95": float(np.percentile(cn_np, 95)),
            }
        )

    # Accumulators
    layer_cos_sum = np.zeros(num_layers, dtype=np.float64)
    layer_rel_delta_sum = np.zeros(num_layers, dtype=np.float64)
    layer_token_count = np.zeros(num_layers, dtype=np.int64)

    # Raw activation stats (kept for backward comparison)
    neuron_abs_sum = np.zeros((num_domains, num_layers, d_ff), dtype=np.float64)
    neuron_active_cnt = np.zeros((num_domains, num_layers, d_ff), dtype=np.int64)

    # Scale-invariant output contribution stats: c_i(x) = |a_i(x)| * ||W_down[:, i]||_2
    neuron_contrib_sum = np.zeros((num_domains, num_layers, d_ff), dtype=np.float64)
    neuron_contrib_sq_sum = np.zeros((num_domains, num_layers, d_ff), dtype=np.float64)
    neuron_contrib_max = np.zeros((num_domains, num_layers, d_ff), dtype=np.float64)
    neuron_rel_contrib_sum = np.zeros((num_domains, num_layers, d_ff), dtype=np.float64)
    neuron_rel_contrib_hit = np.zeros((num_domains, num_layers, d_ff), dtype=np.int64)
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

    def make_ffn_down_hook(layer_idx: int):
        col_norm = down_col_norms[layer_idx]

        def hook(_module, inputs, output):
            # Input to down_proj is exact post-SwiGLU activation: silu(gate(x)) * up(x)
            act = inputs[0].detach().float().abs().reshape(-1, d_ff)
            y_ffn = output.detach().float().reshape(-1, output.shape[-1])
            y_norm = y_ffn.norm(dim=-1, keepdim=True) + 1e-8  # [T, 1]

            cn = col_norm.to(act.device)
            contrib = act * cn.unsqueeze(0)  # [T, d_ff], scale-invariant
            rel_contrib = contrib / y_norm  # [T, d_ff], scale- & layer-norm-invariant

            d_idx = current_domain_idx[0]
            neuron_abs_sum[d_idx, layer_idx] += act.sum(dim=0).cpu().numpy()
            neuron_active_cnt[d_idx, layer_idx] += (act > act_threshold).sum(dim=0).cpu().numpy()
            neuron_contrib_sum[d_idx, layer_idx] += contrib.sum(dim=0).cpu().numpy()
            neuron_contrib_sq_sum[d_idx, layer_idx] += (contrib * contrib).sum(dim=0).cpu().numpy()
            neuron_contrib_max[d_idx, layer_idx] = np.maximum(
                neuron_contrib_max[d_idx, layer_idx],
                contrib.max(dim=0).values.cpu().numpy(),
            )
            neuron_rel_contrib_sum[d_idx, layer_idx] += rel_contrib.sum(dim=0).cpu().numpy()
            neuron_rel_contrib_hit[d_idx, layer_idx] += (rel_contrib > contrib_rel_threshold).sum(dim=0).cpu().numpy()
            if layer_idx == 0:
                domain_token_count[d_idx] += int(act.shape[0])

        return hook

    for idx, layer in enumerate(layers):
        handles.append(layer.register_forward_hook(make_layer_hook(idx)))
        handles.append(layer.mlp.down_proj.register_forward_hook(make_ffn_down_hook(idx)))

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
    mean_contrib = (neuron_contrib_sum / denom).astype(np.float32)
    rms_contrib = np.sqrt(neuron_contrib_sq_sum / denom).astype(np.float32)
    max_contrib = neuron_contrib_max.astype(np.float32)
    mean_rel_contrib = (neuron_rel_contrib_sum / denom).astype(np.float32)
    rel_contrib_rate = (neuron_rel_contrib_hit / denom).astype(np.float32)

    # Raw activation hits (v1 definition)
    raw_hit_count = (active_rate >= 0.10).sum(axis=0)  # [L, d_ff]
    raw_dead_ratio = float((raw_hit_count == 0).mean())
    raw_shared_all_ratio = float((raw_hit_count == num_domains).mean())
    raw_cond_shared = compute_conditional_sharing(raw_dead_ratio, raw_shared_all_ratio)

    # Scale-invariant contribution hits (v1.5 definition)
    si_hit_count = (rel_contrib_rate >= 0.10).sum(axis=0)  # [L, d_ff]
    si_dead_ratio = float((si_hit_count == 0).mean())
    si_shared_all_ratio = float((si_hit_count == num_domains).mean())
    si_single_domain_ratio = float((si_hit_count == 1).mean())
    si_cond_shared = compute_conditional_sharing(si_dead_ratio, si_shared_all_ratio)

    # Per-layer global L1 mean & RMS contribution across domains
    global_mean_contrib = mean_contrib.mean(axis=0)  # [L, d_ff]
    global_rms_contrib = np.sqrt((rms_contrib.astype(np.float64) ** 2).mean(axis=0))  # [L, d_ff]

    layer_rows = []
    for idx in range(num_layers):
        toks = max(int(layer_token_count[idx]), 1)
        l1_counts = effective_energy_counts(global_mean_contrib[idx], svd_thresholds)
        rms_counts = effective_energy_counts(global_rms_contrib[idx], svd_thresholds)
        row: Dict[str, Any] = {
            "layer": idx,
            "mean_io_cosine": round(float(layer_cos_sum[idx] / toks), 6),
            "mean_rel_residual_norm": round(float(layer_rel_delta_sum[idx] / toks), 6),
            "down_col_norm_mean": round(down_col_norm_stats[idx]["mean"], 5),
            "raw_dead_ratio": round(float((raw_hit_count[idx] == 0).mean()), 6),
            "si_dead_ratio": round(float((si_hit_count[idx] == 0).mean()), 6),
            "si_shared_all_ratio": round(float((si_hit_count[idx] == num_domains).mean()), 6),
            "si_single_domain_ratio": round(float((si_hit_count[idx] == 1).mean()), 6),
            "contrib_l1_k90": l1_counts["k90"],
            "contrib_l1_k95": l1_counts["k95"],
            "contrib_l1_k99": l1_counts["k99"],
            "contrib_l1_k90_ratio": round(l1_counts["k90"] / d_ff, 4),
            "contrib_rms_k90": rms_counts["k90"],
            "contrib_rms_k99": rms_counts["k99"],
        }
        if svd_stride > 0 and (idx % svd_stride == 0):
            down_ranks = _svd_energy_ranks(layers[idx].mlp.down_proj.weight, svd_thresholds)
            for k, v in down_ranks.items():
                row[f"down_proj_{k}"] = v
        layer_rows.append(row)

    csv_path = out_dir / "layer_redundancy.csv"
    fieldnames = list(layer_rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(layer_rows)

    if config["output"].get("save_neuron_profile_npz", True):
        np.savez_compressed(
            out_dir / "neuron_domain_profile.npz",
            domains=np.array(domains),
            domain_token_count=domain_token_count,
            mean_abs_act=mean_abs_act,
            active_rate=active_rate,
            mean_contrib=mean_contrib,
            rms_contrib=rms_contrib,
            max_contrib=max_contrib,
            mean_rel_contrib=mean_rel_contrib,
            rel_contrib_rate=rel_contrib_rate,
        )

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
        "raw_ffn_dead_ratio": round(raw_dead_ratio, 6),
        "raw_ffn_shared_all_ratio": round(raw_shared_all_ratio, 6),
        "raw_conditional_shared_ratio": round(raw_cond_shared, 6),
        "si_ffn_dead_ratio": round(si_dead_ratio, 6),
        "si_ffn_shared_all_ratio": round(si_shared_all_ratio, 6),
        "si_ffn_single_domain_ratio": round(si_single_domain_ratio, 6),
        "si_conditional_shared_ratio": round(si_cond_shared, 6),
        "mean_contrib_l1_k90_ratio": round(float(np.mean([r["contrib_l1_k90_ratio"] for r in layer_rows])), 4),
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
    import yaml

    parser = argparse.ArgumentParser(description="Phase 1/1.5 Qwen2.5 scale-invariant redundancy & domain neuron probe")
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
