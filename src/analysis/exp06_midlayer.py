"""Exp-06: Mid-to-deep dense FFN minimal functional representation study.

Investigates:
  1. Activation Gram spectrum G_l = (1/T) H_l^T H_l, effective activation rank,
     massive-activation outlier channels (e.g., Layer 2), and pairwise channel
     cosine correlation (near-equivalent neurons).
  2. Equal-parameter head-to-head comparison on transition (L6), low-cosine
     control (L11), and high-cosine dense plateau (L21, L22, and joint L21+L22)
     at FFN parameter reduction rates [20%, 35%, 50%]:
       - M0_static_svd:  Static truncated SVD on gate/up/down (control)
       - M1_rms_ridge:   SI-RMS channel pruning + closed-form ridge on down_proj
       - M2a_merge_only: Near-equivalent neuron absorption into SI-RMS anchors
       - M2b_merge_ridge:Near-equivalent absorption + closed-form ridge on down_proj
       - M3_asvd:        Activation-whitened low-rank SVD (SVD-LLM) on gate/up/down
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from src.analysis.redundancy_probe import effective_energy_counts, load_domain_probes


def equal_param_rank(in_features: int, out_features: int, reduction_pct: float) -> int:
    """Rank r such that r*(in + out) <= (1 - reduction_pct/100) * in * out."""
    if not 0.0 <= reduction_pct < 100.0:
        raise ValueError(f"Invalid reduction_pct: {reduction_pct}")
    target_params = (1.0 - reduction_pct / 100.0) * (in_features * out_features)
    r = int(target_params // (in_features + out_features))
    return max(1, min(r, min(in_features, out_features)))


def equal_param_channels(d_ff: int, reduction_pct: float) -> int:
    """Kept SwiGLU channels k for exact FFN parameter reduction_pct."""
    if not 0.0 <= reduction_pct < 100.0:
        raise ValueError(f"Invalid reduction_pct: {reduction_pct}")
    return max(1, min(d_ff, int(round(d_ff * (1.0 - reduction_pct / 100.0)))))


def static_low_rank_weight(W, rank: int):
    """Exact rank-r static Frobenius approximation of W [out, in]."""
    import torch

    wf = W.detach().float()
    u, s, vh = torch.linalg.svd(wf, full_matrices=False)
    r = min(rank, s.numel())
    return (u[:, :r] * s[:r].unsqueeze(0)) @ vh[:r, :]


def whitened_asvd_weight(W, X_in, rank: int, damp: float = 1e-4):
    """Activation-whitened rank-r approximation minimizing || X_in @ (W - W_hat)^T ||_F^2.

    W: [out, in], X_in: [T, in]. Uses eigendecomposition of C = X^T X / T + eps*I
    for numerical stability even when X_in is rank-deficient or has massive outliers.
    """
    import torch

    wf = W.detach().float()
    xf = X_in.detach().float().to(wf.device)
    t_cnt = max(xf.shape[0], 1)
    cov = (xf.T @ xf) / t_cnt
    diag_mean = float(cov.diagonal().mean().item())
    eps = max(damp * max(diag_mean, 1e-6), 1e-6)
    cov.diagonal().add_(eps)

    # Symmetric eigendecomposition: cov = Q diag(eig) Q^T
    eigvals, q = torch.linalg.eigh(cov)
    eigvals = torch.clamp(eigvals, min=eps)
    sqrt_eig = torch.sqrt(eigvals)
    inv_sqrt_eig = 1.0 / sqrt_eig

    # S = Q diag(sqrt_eig), S^{-1} = diag(inv_sqrt_eig) Q^T
    w_white = (wf @ q) * sqrt_eig.unsqueeze(0)  # [out, in]
    u, s, vh = torch.linalg.svd(w_white, full_matrices=False)
    r = min(rank, s.numel())
    w_white_r = (u[:, :r] * s[:r].unsqueeze(0)) @ vh[:r, :]
    w_hat = (w_white_r * inv_sqrt_eig.unsqueeze(0)) @ q.T
    return w_hat


def absorb_near_equivalent_channels(H, W_down, keep_indices: Sequence[int]):
    """Absorb every pruned channel j into its highest-|cos| anchor in keep_indices.

    For each j not in keep, finds i* = argmax_{i in keep} |cos(h_i, h_j)|, computes
    1D optimal projection alpha = (h_{i*} . h_j) / (||h_{i*}||^2 + eps), and updates
    W_down_keep[:, pos(i*)] += alpha * W_down[:, j].
    Returns (W_down_absorbed [hidden, k], mean_max_abs_cos_of_pruned).
    """
    import torch

    hf = H.detach().float()  # [T, d_ff]
    wf = W_down.detach().float()  # [hidden, d_ff]
    d_ff = hf.shape[1]

    keep_t = torch.tensor(list(keep_indices), dtype=torch.long, device=hf.device)
    mask = torch.ones(d_ff, dtype=torch.bool, device=hf.device)
    mask[keep_t] = False
    prune_t = torch.nonzero(mask, as_tuple=False).squeeze(-1)

    w_absorbed = wf[:, keep_t].clone()
    if prune_t.numel() == 0:
        return w_absorbed, 1.0

    h_keep = hf[:, keep_t]  # [T, k]
    h_prune = hf[:, prune_t]  # [T, m]

    keep_sq = (h_keep * h_keep).sum(dim=0)  # [k]
    keep_norm = torch.sqrt(keep_sq + 1e-12)
    prune_norm = torch.sqrt((h_prune * h_prune).sum(dim=0) + 1e-12)

    # Chunk over pruned channels to bound peak memory
    chunk_size = 1024
    max_cos_sum = 0.0
    for start in range(0, prune_t.numel(), chunk_size):
        end = min(start + chunk_size, prune_t.numel())
        p_idx = prune_t[start:end]
        hp = h_prune[:, start:end]  # [T, c]
        pn = prune_norm[start:end]  # [c]

        dots = h_keep.T @ hp  # [k, c]
        cos = dots / (keep_norm.unsqueeze(1) * pn.unsqueeze(0) + 1e-12)
        best_abs_cos, best_pos = cos.abs().max(dim=0)  # [c]
        max_cos_sum += float(best_abs_cos.sum().item())

        best_dots = dots[best_pos, torch.arange(end - start, device=hf.device)]
        alphas = best_dots / (keep_sq[best_pos] + 1e-8)  # [c]
        # Weighted columns to scatter-add into w_absorbed [hidden, k]
        contrib = wf[:, p_idx] * alphas.unsqueeze(0)  # [hidden, c]
        w_absorbed.index_add_(1, best_pos, contrib)

    mean_max_cos = max_cos_sum / max(int(prune_t.numel()), 1)
    return w_absorbed, mean_max_cos


def analyze_layer_spectrum(H, W_down, top_n_outliers: int = 10) -> Dict[str, Any]:
    """Compute Gram eigenvalue effective rank, massive-activation outliers, and channel cosine stats."""
    import torch

    hf = H.detach().float()  # [T, d_ff]
    t_cnt, d_ff = hf.shape
    ch_sq = (hf * hf).sum(dim=0) / max(t_cnt, 1)  # diag of G = H^T H / T
    trace_g = float(ch_sq.sum().item()) + 1e-12
    top_vals, top_idx = torch.topk(ch_sq, k=min(top_n_outliers, d_ff))
    outlier_list = [
        {
            "channel": int(idx.item()),
            "mean_sq_act": round(float(val.item()), 4),
            "trace_share_pct": round(float(val.item()) / trace_g * 100.0, 4),
        }
        for val, idx in zip(top_vals, top_idx)
    ]

    # Exact nonzero eigenvalues of G = (1/T) H^T H via smaller T x T Gram H H^T / T (when T < d_ff)
    if t_cnt <= d_ff:
        small_g = (hf @ hf.T) / max(t_cnt, 1)
        eigs = torch.linalg.eigvalsh(small_g).clamp(min=0.0).flip(0)
    else:
        big_g = (hf.T @ hf) / max(t_cnt, 1)
        eigs = torch.linalg.eigvalsh(big_g).clamp(min=0.0).flip(0)
    act_ranks = effective_energy_counts(eigs.cpu().tolist(), [0.90, 0.95, 0.99])

    # Sample pairwise channel |cos| (exact max off-diagonal |cos| over up to 2048 top-RMS channels)
    col_norm = W_down.detach().float().to(hf.device).norm(dim=0)
    rms_si = torch.sqrt(ch_sq) * col_norm
    sample_n = min(2048, d_ff)
    sample_idx = torch.topk(rms_si, k=sample_n).indices
    hs = hf[:, sample_idx]
    hs = hs / (hs.norm(dim=0, keepdim=True) + 1e-12)
    corr = (hs.T @ hs).abs()
    corr.fill_diagonal_(0.0)
    max_off = corr.max(dim=1).values

    return {
        "num_tokens": int(t_cnt),
        "d_ff": int(d_ff),
        "trace_G": round(trace_g, 4),
        "mean_diag_G": round(trace_g / d_ff, 6),
        "top1_trace_share_pct": outlier_list[0]["trace_share_pct"] if outlier_list else 0.0,
        "top5_trace_share_pct": round(sum(x["trace_share_pct"] for x in outlier_list[:5]), 4),
        "top_outliers": outlier_list,
        "act_gram_rank_max": int(eigs.numel()),
        "act_gram_r90": act_ranks["k90"],
        "act_gram_r95": act_ranks["k95"],
        "act_gram_r99": act_ranks["k99"],
        "top2048_frac_max_cos_gt_050": round(float((max_off > 0.50).float().mean().item()), 4),
        "top2048_frac_max_cos_gt_070": round(float((max_off > 0.70).float().mean().item()), 4),
        "top2048_frac_max_cos_gt_085": round(float((max_off > 0.85).float().mean().item()), 4),
        "top2048_median_max_cos": round(float(max_off.median().item()), 4),
    }


def _format_prompts(tokenizer, prompts: Sequence[str], use_chat_template: bool) -> List[str]:
    if not use_chat_template or not hasattr(tokenizer, "apply_chat_template"):
        return list(prompts)
    formatted = []
    for p in prompts:
        msgs = [{"role": "user", "content": p}]
        formatted.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    return formatted


@contextmanager
def restore_mlp_weights(layers, target_layers: Sequence[int]):
    """Backup and unconditionally restore gate_proj, up_proj, down_proj weights."""
    import torch

    backup = {}
    for l in target_layers:
        mlp = layers[l].mlp
        backup[l] = (
            mlp.gate_proj.weight.detach().clone(),
            mlp.up_proj.weight.detach().clone(),
            mlp.down_proj.weight.detach().clone(),
        )
    try:
        yield backup
    finally:
        with torch.no_grad():
            for l, (wg, wu, wd) in backup.items():
                mlp = layers[l].mlp
                mlp.gate_proj.weight.copy_(wg)
                mlp.up_proj.weight.copy_(wu)
                mlp.down_proj.weight.copy_(wd)


def run_exp06(config: Dict[str, Any], model_dir: str | None, run_name: str | None, force: bool = False) -> Path:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.analysis.redundancy_probe import _resolve_dtype
    from src.analysis.shallow_ablation_eval import (
        _build_eval_sequences,
        _evaluate_model_against_ref,
        solve_ridge_down_proj,
    )

    model_path = model_dir or os.environ.get("MODEL_DIR") or config["model"]["path"]
    exp_name = run_name or os.environ.get("RUN_NAME") or config["experiment"]["name"]
    out_root = Path(os.environ.get("RUNS_ROOT") or config["output"]["root_dir"])
    out_dir = out_root / exp_name

    if out_dir.exists() and any(out_dir.iterdir()) and not force:
        raise RuntimeError(f"Output directory is non-empty: {out_dir}. Use a new RUN_NAME or --force.")
    out_dir.mkdir(parents=True, exist_ok=True)

    spectrum_layers = [int(x) for x in config["experiment"]["spectrum_layers"]]
    layer_groups: List[Dict[str, Any]] = config["experiment"]["layer_groups"]
    reduction_rates = [float(x) for x in config["experiment"]["reduction_pcts"]]
    methods = list(config["experiment"]["methods"])
    ridge_lambda = float(config["experiment"].get("ridge_lambda", 1e-2))
    asvd_damp = float(config["experiment"].get("asvd_damp", 1e-4))
    use_chat_template = bool(config["data"].get("use_chat_template", True))
    max_prompt_len = int(config["data"].get("max_prompt_len", 256))
    ref_new_tokens = int(config["data"].get("reference_new_tokens", 32))

    all_eval_layers = sorted(set(spectrum_layers).union(*(g["layers"] for g in layer_groups)))

    cal_dict = load_domain_probes(Path(config["data"]["calibration_path"]))
    reg_dict = load_domain_probes(Path(config["data"]["regression_path"]))
    if set(cal_dict).intersection(reg_dict):
        raise ValueError("Calibration and regression domains overlap")

    cal_raw = [p for items in cal_dict.values() for p in items]
    reg_raw = [p for items in reg_dict.values() for p in items]

    t0 = time.time()
    print(f"[exp06] Loading model from {model_path}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        torch_dtype=_resolve_dtype(config["model"].get("dtype", "bfloat16")),
        device_map={"": 0 if torch.cuda.is_available() else "cpu"},
    )
    model.eval()
    device = next(model.parameters()).device
    layers = model.model.layers
    d_model = int(layers[0].mlp.down_proj.out_features)
    d_ff = int(layers[0].mlp.down_proj.in_features)

    cal_prompts = _format_prompts(tokenizer, cal_raw, use_chat_template)
    reg_prompts = _format_prompts(tokenizer, reg_raw, use_chat_template)

    print(f"[exp06] Building A0 rollout sequences (cal={len(cal_prompts)}, reg={len(reg_prompts)}, chat_template={use_chat_template})...", flush=True)
    cal_seqs = _build_eval_sequences(model, tokenizer, cal_prompts, max_prompt_len, ref_new_tokens)
    reg_seqs = _build_eval_sequences(model, tokenizer, reg_prompts, max_prompt_len, ref_new_tokens)

    # Capture calibration MLP inputs X (to gate_proj) and post-SwiGLU H (to down_proj), plus A0 references
    X_cal: Dict[int, List[torch.Tensor]] = {l: [] for l in all_eval_layers}
    H_cal: Dict[int, List[torch.Tensor]] = {l: [] for l in all_eval_layers}
    Y_cal: Dict[int, List[torch.Tensor]] = {l: [] for l in all_eval_layers}

    handles = []
    for l in all_eval_layers:
        def make_x_hook(idx: int):
            def hook(_m, inputs):
                X_cal[idx].append(inputs[0].detach().reshape(-1, d_model).half().cpu())
            return hook

        def make_h_hook(idx: int):
            def hook(_m, inputs, output):
                H_cal[idx].append(inputs[0].detach().reshape(-1, d_ff).half().cpu())
                Y_cal[idx].append(output.detach().reshape(-1, d_model).half().cpu())
            return hook

        handles.append(layers[l].mlp.gate_proj.register_forward_pre_hook(make_x_hook(l)))
        handles.append(layers[l].mlp.down_proj.register_forward_hook(make_h_hook(l)))

    try:
        print("[exp06] Capturing A0 references & calibration activations...", flush=True)
        a0_cal, ref_cal_logits, ref_cal_ffn = _evaluate_model_against_ref(model, all_eval_layers, cal_seqs, None, None)
    finally:
        for h in handles:
            h.remove()

    a0_reg, ref_reg_logits, ref_reg_ffn = _evaluate_model_against_ref(model, all_eval_layers, reg_seqs, None, None)

    X_cat = {l: torch.cat(X_cal[l], dim=0) for l in all_eval_layers}
    H_cat = {l: torch.cat(H_cal[l], dim=0) for l in all_eval_layers}
    Y_cat = {l: torch.cat(Y_cal[l], dim=0) for l in all_eval_layers}

    # Part 1: Gram spectrum & outlier audit
    print(f"[exp06] Part 1: Analyzing Gram spectrum & outliers on layers {spectrum_layers}...", flush=True)
    spectrum_report = {}
    for l in spectrum_layers:
        spec = analyze_layer_spectrum(H_cat[l].to(device), layers[l].mlp.down_proj.weight)
        spectrum_report[str(l)] = spec
        print(
            f"  L{l:02d}: trace={spec['trace_G']:.1f} | top1={spec['top1_trace_share_pct']:.2f}% "
            f"(ch {spec['top_outliers'][0]['channel']}) | top5={spec['top5_trace_share_pct']:.2f}% | "
            f"act_r90/r99={spec['act_gram_r90']}/{spec['act_gram_r99']} (of {spec['act_gram_rank_max']}) | "
            f"med_max_cos={spec['top2048_median_max_cos']:.3f} (>0.7:{spec['top2048_frac_max_cos_gt_070']:.1%})",
            flush=True,
        )

    with (out_dir / "exp06_spectrum.json").open("w", encoding="utf-8") as f:
        json.dump(spectrum_report, f, ensure_ascii=False, indent=2)

    # Precompute SI-RMS channel rankings per layer
    rms_ranks: Dict[int, List[int]] = {}
    for l in all_eval_layers:
        hf = H_cat[l].float().to(device)
        cn = layers[l].mlp.down_proj.weight.detach().float().norm(dim=0)
        rms_si = torch.sqrt((hf * hf).mean(dim=0)) * cn
        rms_ranks[l] = torch.argsort(rms_si, descending=True).cpu().tolist()

    # Part 2: Equal-parameter comparison across layer groups, rates, and methods
    rows: List[Dict[str, Any]] = []
    detailed_results: Dict[str, Any] = {
        "A0_reference": {"cal": a0_cal, "reg": a0_reg},
    }

    total_cases = len(layer_groups) * len(reduction_rates) * len(methods)
    step = 0
    for grp in layer_groups:
        g_name = grp["name"]
        g_layers = [int(x) for x in grp["layers"]]
        # Slice reference FFN dicts to just g_layers
        ref_cal_g = {l: ref_cal_ffn[l] for l in g_layers}
        ref_reg_g = {l: ref_reg_ffn[l] for l in g_layers}

        for pct in reduction_rates:
            k_keep = equal_param_channels(d_ff, pct)
            r_low = equal_param_rank(d_ff, d_model, pct)
            for method in methods:
                step += 1
                case_id = f"{g_name}_p{int(pct)}_{method}"
                extra_info: Dict[str, Any] = {"k_keep": k_keep, "low_rank_r": r_low}

                with restore_mlp_weights(layers, g_layers) as backup:
                    with torch.no_grad():
                        for l in g_layers:
                            wg_orig, wu_orig, wd_orig = backup[l]
                            mlp = layers[l].mlp

                            if method == "M0_static_svd":
                                mlp.gate_proj.weight.copy_(static_low_rank_weight(wg_orig, r_low).to(wg_orig.dtype))
                                mlp.up_proj.weight.copy_(static_low_rank_weight(wu_orig, r_low).to(wu_orig.dtype))
                                mlp.down_proj.weight.copy_(static_low_rank_weight(wd_orig, r_low).to(wd_orig.dtype))

                            elif method == "M1_rms_ridge":
                                keep = sorted(rms_ranks[l][:k_keep])
                                w_sub, eff_lam = solve_ridge_down_proj(
                                    H_cat[l][:, keep].to(device),
                                    Y_cat[l].to(device),
                                    wd_orig[:, keep],
                                    ridge_lambda=ridge_lambda,
                                    return_lambda=True,
                                )
                                mlp.down_proj.weight.zero_()
                                mlp.down_proj.weight[:, keep] = w_sub.to(wd_orig.dtype)
                                extra_info[f"L{l}_lambda"] = eff_lam

                            elif method in ("M2a_merge_only", "M2b_merge_ridge"):
                                keep = sorted(rms_ranks[l][:k_keep])
                                w_abs, mean_cos = absorb_near_equivalent_channels(
                                    H_cat[l].to(device), wd_orig, keep
                                )
                                extra_info[f"L{l}_merge_mean_cos"] = round(mean_cos, 4)
                                if method == "M2b_merge_ridge":
                                    w_sub, eff_lam = solve_ridge_down_proj(
                                        H_cat[l][:, keep].to(device),
                                        Y_cat[l].to(device),
                                        w_abs,
                                        ridge_lambda=ridge_lambda,
                                        return_lambda=True,
                                    )
                                    extra_info[f"L{l}_lambda"] = eff_lam
                                else:
                                    w_sub = w_abs
                                mlp.down_proj.weight.zero_()
                                mlp.down_proj.weight[:, keep] = w_sub.to(wd_orig.dtype)

                            elif method == "M3_asvd":
                                x_in = X_cat[l].to(device)
                                h_in = H_cat[l].to(device)
                                mlp.gate_proj.weight.copy_(whitened_asvd_weight(wg_orig, x_in, r_low, damp=asvd_damp).to(wg_orig.dtype))
                                mlp.up_proj.weight.copy_(whitened_asvd_weight(wu_orig, x_in, r_low, damp=asvd_damp).to(wu_orig.dtype))
                                mlp.down_proj.weight.copy_(whitened_asvd_weight(wd_orig, h_in, r_low, damp=asvd_damp).to(wd_orig.dtype))

                            else:
                                raise ValueError(f"Unknown method: {method}")

                    cal_m, _, _ = _evaluate_model_against_ref(model, g_layers, cal_seqs, ref_cal_logits, ref_cal_g)
                    reg_m, _, _ = _evaluate_model_against_ref(model, g_layers, reg_seqs, ref_reg_logits, ref_reg_g)

                row = {
                    "case": case_id,
                    "layer_group": g_name,
                    "layers": ",".join(str(x) for x in g_layers),
                    "reduction_pct": pct,
                    "method": method,
                    "cal_e_ffn": cal_m["mean_e_ffn"],
                    "cal_kl": cal_m["logits_kl"],
                    "reg_e_ffn": reg_m["mean_e_ffn"],
                    "reg_ffn_cos": reg_m["mean_ffn_cosine"],
                    "reg_kl": reg_m["logits_kl"],
                    "reg_ppl": reg_m["ppl"],
                    "reg_top1": reg_m["top1_agreement"],
                }
                rows.append(row)
                detailed_results[case_id] = {"cal": cal_m, "reg": reg_m, "meta": extra_info}
                with (out_dir / "exp06_progress.jsonl").open("a", encoding="utf-8") as pf:
                    pf.write(json.dumps({case_id: row}, ensure_ascii=False) + "\n")
                print(
                    f"[{step}/{total_cases}] {case_id:28s} | Reg E_FFN={row['reg_e_ffn']:.4f} "
                    f"Cos={row['reg_ffn_cos']:.4f} KL={row['reg_kl']:.5f} PPL={row['reg_ppl']:.3f} Top1={row['reg_top1']:.2%}",
                    flush=True,
                )

    csv_path = out_dir / "exp06_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "run_name": exp_name,
        "model_path": model_path,
        "use_chat_template": use_chat_template,
        "elapsed_sec": round(time.time() - t0, 2),
        "a0_reg_ppl": a0_reg["ppl"],
        "spectrum": spectrum_report,
        "results": detailed_results,
    }
    with (out_dir / "exp06_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[exp06] Completed in {summary['elapsed_sec']}s -> {out_dir}", flush=True)
    return out_dir


def main() -> None:
    import yaml

    parser = argparse.ArgumentParser(description="Exp-06: Mid-layer dense FFN minimal functional representation study")
    parser.add_argument("--config", default="configs/exp06_midlayer_3b.yaml")
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.dry_run:
        cal = load_domain_probes(Path(cfg["data"]["calibration_path"]))
        reg = load_domain_probes(Path(cfg["data"]["regression_path"]))
        n_cases = len(cfg["experiment"]["layer_groups"]) * len(cfg["experiment"]["reduction_pcts"]) * len(cfg["experiment"]["methods"])
        print("Cal prompts:", sum(len(v) for v in cal.values()), "Reg prompts:", sum(len(v) for v in reg.values()))
        print("Spectrum layers:", cfg["experiment"]["spectrum_layers"])
        print("Total compression cases:", n_cases)
        return

    run_exp06(cfg, model_dir=args.model_dir, run_name=args.run_name, force=args.force)


if __name__ == "__main__":
    main()
