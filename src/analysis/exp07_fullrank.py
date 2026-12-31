"""Exp-07: Streaming O(1)-memory full-rank mid-layer comparison & L2 ch3189 causal swap.

Solves Exp-06's two bottlenecks:
  1. Eliminates OOM at 60k+ calibration tokens by streaming additive sufficient statistics:
       G_X = sum(X^T X), G_H = sum(H^T H), C_HY = sum(H^T Y)
     giving exact closed-form Ridge (M1), Whitened ASVD (M3_orig), and Coupled
     Reduced-Rank Regression (M3_coupled on compressed gate/up activations H_tilde)
     in constant O(1) memory (~600 MB per tracked layer).
  2. Runs three cleanly separated parts (--part sample_curve | lambda_sweep | ch3189_swap | all):
       - sample_curve: Nested token budgets [3k, 12k, 30k, 60k] on L06, L21, L22, L21+22
                       comparing M1_rms_ridge, M3_asvd_orig, and M3_asvd_coupled.
       - lambda_sweep: Hyperparameter sweep of ridge_lambda & asvd_damp on Validation at 60k.
       - ch3189_swap:  Exact causal swap of Layer 2 channel 3189 under Exp-05 protocol
                       (comparing recomputed vs fixed eff_lambda to separate channel vs lambda).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from src.analysis.exp06_midlayer import (
    _format_prompts,
    equal_param_channels,
    equal_param_rank,
    restore_mlp_weights,
)


def solve_ridge_from_gram(
    G_H,
    C_HY,
    W_orig,
    keep_indices: Sequence[int],
    ridge_lambda: float = 1e-2,
    fixed_eff_lambda: float | None = None,
):
    """Exact closed-form ridge calibration from streamed (G_H, C_HY) in O(1) token memory.

    Mathematically identical to solve_ridge_down_proj(H[:, keep], Y, W_orig[:, keep]).
    Returns (W_cal [hidden, k], eff_lambda).
    """
    import torch

    keep = torch.tensor(list(keep_indices), dtype=torch.long, device=G_H.device)
    G_k = G_H.index_select(0, keep).index_select(1, keep).float().clone()
    C_k = C_HY.index_select(0, keep).float()
    W_k = W_orig.float().to(G_H.device).index_select(1, keep)

    rhs = C_k - G_k @ W_k.T  # [k, hidden]
    if fixed_eff_lambda is not None:
        eff_lambda = float(fixed_eff_lambda)
    else:
        diag_mean = float(G_k.diagonal().mean().item())
        eff_lambda = max(ridge_lambda * max(diag_mean, 1e-6), 1e-6)
    G_k.diagonal().add_(eff_lambda)

    dW_T = torch.linalg.solve(G_k, rhs)  # [k, hidden]
    return W_k + dW_T.T, eff_lambda


def whitened_asvd_from_gram(W, G_in, num_tokens: int, rank: int, damp: float = 1e-4):
    """Exact activation-whitened rank-r SVD from streamed G_in = sum(X^T X)."""
    import torch

    wf = W.detach().float()
    cov = G_in.detach().float().to(wf.device) / max(int(num_tokens), 1)
    diag_mean = float(cov.diagonal().mean().item())
    eps = max(damp * max(diag_mean, 1e-6), 1e-6)
    cov = cov.clone()
    cov.diagonal().add_(eps)

    eigvals, q = torch.linalg.eigh(cov)
    eigvals = torch.clamp(eigvals, min=eps)
    sqrt_eig = torch.sqrt(eigvals)
    inv_sqrt_eig = 1.0 / sqrt_eig

    w_white = (wf @ q) * sqrt_eig.unsqueeze(0)
    u, s, vh = torch.linalg.svd(w_white, full_matrices=False)
    r = min(rank, s.numel())
    w_white_r = (u[:, :r] * s[:r].unsqueeze(0)) @ vh[:r, :]
    return (w_white_r * inv_sqrt_eig.unsqueeze(0)) @ q.T


def coupled_rrr_from_gram(G_H_tilde, C_H_tilde_Y, num_tokens: int, rank: int, damp: float = 1e-4):
    """Exact rank-r Reduced-Rank Regression minimizing || H_tilde @ W^T - Y ||_F^2.

    Uses eigendecomposition of C = G_H_tilde / T + eps * I = Q diag(eig) Q^T:
      M = diag(1/sqrt(eig)) Q^T (C_H_tilde_Y / T)
      M_r = SVD_r(M)
      W_hat^T = Q diag(1/sqrt(eig)) M_r
    """
    import torch

    t_cnt = max(int(num_tokens), 1)
    cov = G_H_tilde.detach().float() / t_cnt
    B = C_H_tilde_Y.detach().float().to(cov.device) / t_cnt

    diag_mean = float(cov.diagonal().mean().item())
    eps = max(damp * max(diag_mean, 1e-6), 1e-6)
    cov = cov.clone()
    cov.diagonal().add_(eps)

    eigvals, q = torch.linalg.eigh(cov)
    eigvals = torch.clamp(eigvals, min=eps)
    inv_sqrt_eig = 1.0 / torch.sqrt(eigvals)

    # S^{-1} B = diag(1/sqrt(eig)) Q^T B  -> shape [d_ff, d_model]
    M = (q.T @ B) * inv_sqrt_eig.unsqueeze(1)
    u, s, vh = torch.linalg.svd(M, full_matrices=False)
    r = min(rank, s.numel())
    M_r = (u[:, :r] * s[:r].unsqueeze(0)) @ vh[:r, :]
    A_r = q @ (M_r * inv_sqrt_eig.unsqueeze(1))  # [d_ff, d_model]
    return A_r.T  # [d_model, d_ff]


def _load_jsonl_prompts(path: Path, limit: int | None = None) -> List[str]:
    prompts: List[str] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            prompts.append(str(obj["prompt"]))
            if limit is not None and len(prompts) >= limit:
                break
    return prompts


def _stream_coupled_down_gram(model, layer_idx: int, wg_comp, wu_comp, cal_token_batches, device):
    """Stream (G_H_tilde, C_H_tilde_Y) for a single layer with compressed gate/up against A0 Y_orig."""
    import torch
    import torch.nn.functional as F

    mlp = model.model.layers[layer_idx].mlp
    wg_orig = mlp.gate_proj.weight.detach()
    wu_orig = mlp.up_proj.weight.detach()
    wd_orig = mlp.down_proj.weight.detach()

    d_ff = int(wd_orig.shape[1])
    d_model = int(wd_orig.shape[0])
    G_Ht = torch.zeros((d_ff, d_ff), dtype=torch.float32, device=device)
    C_HtY = torch.zeros((d_ff, d_model), dtype=torch.float32, device=device)
    total_toks = 0

    def hook(_m, inputs):
        nonlocal total_toks
        x = inputs[0].detach().reshape(-1, d_model)
        # Original FFN output Y_orig on A0's x
        h_orig = F.silu(F.linear(x, wg_orig)) * F.linear(x, wu_orig)
        y_orig = F.linear(h_orig, wd_orig).float()
        # Compressed gate/up activation H_tilde on the same x
        h_tilde = (F.silu(F.linear(x, wg_comp)) * F.linear(x, wu_comp)).float()

        G_Ht.add_(h_tilde.T @ h_tilde)
        C_HtY.add_(h_tilde.T @ y_orig)
        total_toks += int(x.shape[0])

    handle = mlp.gate_proj.register_forward_pre_hook(hook)
    try:
        with torch.no_grad():
            for ids in cal_token_batches:
                _ = model.model(input_ids=ids.to(device), use_cache=False)
    finally:
        handle.remove()

    return G_Ht, C_HtY, total_toks


def _run_ch3189_swap(model, tokenizer, cfg: Dict[str, Any], out_dir: Path) -> List[Dict[str, Any]]:
    """Part 3: Exact causal swap of Layer 2 channel 3189 under Exp-05 protocol."""
    import numpy as np
    import torch
    from src.analysis.exp05 import allocate, mask_for, probes, rankings
    from src.analysis.shallow_ablation_eval import _build_eval_sequences, _evaluate_model_against_ref

    swap_cfg = cfg["ch3189_swap"]
    target_layers = [1, 2, 3, 4]
    seeds = [int(s) for s in swap_cfg["seeds"]]
    target_ch = int(swap_cfg.get("channel", 3189))
    anchor_pct = float(swap_cfg.get("anchor_pct", 72.17))
    ridge_lambda = float(swap_cfg.get("ridge_lambda", 0.01))

    splits = probes(
        {
            "calibration_path": swap_cfg["calibration_path"],
            "regression_path": swap_cfg["regression_path"],
        }
    )
    device = next(model.parameters()).device
    layers = model.model.layers
    d_ff = int(layers[0].mlp.down_proj.in_features)
    d_model = int(layers[0].mlp.down_proj.out_features)

    # Match Exp-05 raw prompt protocol (no chat template)
    cal_seqs = _build_eval_sequences(model, tokenizer, [p for _, p in splits["calibration"]], 256, 32)
    reg_seqs = _build_eval_sequences(model, tokenizer, [p for _, p in splits["regression"]], 256, 32)

    # Stream G_H, C_HY for layers 1..4 on cal_seqs + capture A0 inputs for Exp-05 ranking
    G_H = {l: torch.zeros((d_ff, d_ff), dtype=torch.float32, device=device) for l in target_layers}
    C_HY = {l: torch.zeros((d_ff, d_model), dtype=torch.float32, device=device) for l in target_layers}
    cal_act_chunks = {l: [] for l in target_layers}
    handles = []
    for l in target_layers:
        def make_h(idx: int):
            def hook(_m, inputs, output):
                h = inputs[0].detach().reshape(-1, d_ff).float()
                y = output.detach().reshape(-1, d_model).float()
                G_H[idx].add_(h.T @ h)
                C_HY[idx].add_(h.T @ y)
                cal_act_chunks[idx].append(h.half().cpu())
            return hook
        handles.append(layers[l].mlp.down_proj.register_forward_hook(make_h(l)))

    try:
        _, _, _ = _evaluate_model_against_ref(model, target_layers, cal_seqs, None, None)
    finally:
        for h in handles:
            h.remove()

    _, ref_reg_logits, ref_reg_ffn = _evaluate_model_against_ref(model, target_layers, reg_seqs, None, None)
    orig_w = {l: layers[l].mlp.down_proj.weight.detach().clone() for l in target_layers}
    ranks, k99, _ = rankings(cal_act_chunks, orig_w, {"seeds": seeds, "max_protect_fraction": 0.01})
    budget = allocate(k99, d_ff, anchor_pct, "k99")

    rows: List[Dict[str, Any]] = []
    print(f"[exp07:ch3189] Running causal swap on L2 ch={target_ch} across seeds {seeds}...", flush=True)

    for seed in seeds:
        base_idx = mask_for("A9", seed, ranks, budget)
        has_ch = target_ch in base_idx[2]

        # Build swapped L2 index list keeping exact same width
        swapped_l2 = list(base_idx[2])
        if has_ch:
            # Swap OUT target_ch, bring in first excluded channel from seed permutation
            perm_l2 = ranks[seed][2]
            replacement = next(c for c in perm_l2[budget[2]:] if c != target_ch)
            swapped_l2.remove(target_ch)
            swapped_l2.append(replacement)
            action = "swap_out_3189"
        else:
            # Swap IN target_ch, drop last kept channel
            dropped = swapped_l2[-1]
            swapped_l2.remove(dropped)
            swapped_l2.append(target_ch)
            action = "swap_in_3189"
        swapped_l2 = sorted(swapped_l2)

        # First evaluate unmodified A9 to record its exact L2 eff_lambda
        base_l2_lambda = None
        for variant, l2_keep, use_fixed_lam in (
            ("orig_A9", base_idx[2], False),
            (f"{action}_recomp_lam", swapped_l2, False),
            (f"{action}_fixed_lam", swapped_l2, True),
        ):
            idx_map = dict(base_idx)
            idx_map[2] = l2_keep
            with restore_mlp_weights(layers, target_layers):
                l2_lam_used = None
                with torch.no_grad():
                    for l in target_layers:
                        fix_lam = base_l2_lambda if (l == 2 and use_fixed_lam) else None
                        w_sub, eff_lam = solve_ridge_from_gram(
                            G_H[l], C_HY[l], orig_w[l], idx_map[l],
                            ridge_lambda=ridge_lambda, fixed_eff_lambda=fix_lam,
                        )
                        if l == 2:
                            l2_lam_used = eff_lam
                            if variant == "orig_A9":
                                base_l2_lambda = eff_lam
                        layers[l].mlp.down_proj.weight.zero_()
                        layers[l].mlp.down_proj.weight[:, idx_map[l]] = w_sub.to(orig_w[l].dtype)
                reg_m, _, _ = _evaluate_model_against_ref(model, target_layers, reg_seqs, ref_reg_logits, ref_reg_ffn)

            row = {
                "seed": seed,
                "orig_has_3189": has_ch,
                "variant": variant,
                "l2_eff_lambda": round(float(l2_lam_used), 6),
                "l2_e_ffn": reg_m["per_layer"]["2"]["e_ffn"],
                "l3_e_ffn": reg_m["per_layer"]["3"]["e_ffn"],
                "l4_e_ffn": reg_m["per_layer"]["4"]["e_ffn"],
                "reg_kl": reg_m["logits_kl"],
                "reg_ppl": reg_m["ppl"],
                "reg_top1": reg_m["top1_agreement"],
            }
            rows.append(row)
            print(
                f"  seed={seed} {variant:22s} | L2_lam={row['l2_eff_lambda']:10.4g} | "
                f"L2/L3/L4 E={row['l2_e_ffn']:.4f}/{row['l3_e_ffn']:.4f}/{row['l4_e_ffn']:.4f} | "
                f"KL={row['reg_kl']:.5f} Top1={row['reg_top1']:.2%}",
                flush=True,
            )

    csv_path = out_dir / "exp07_ch3189_swap.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def run_exp07(config: Dict[str, Any], model_dir: str | None, run_name: str | None, part: str = "all", force: bool = False) -> Path:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.analysis.redundancy_probe import _resolve_dtype
    from src.analysis.shallow_ablation_eval import _build_eval_sequences, _evaluate_model_against_ref

    model_path = model_dir or os.environ.get("MODEL_DIR") or config["model"]["path"]
    exp_name = run_name or os.environ.get("RUN_NAME") or config["experiment"]["name"]
    out_root = Path(os.environ.get("RUNS_ROOT") or config["output"]["root_dir"])
    out_dir = out_root / exp_name

    if out_dir.exists() and any(out_dir.iterdir()) and not force:
        raise RuntimeError(f"Output directory is non-empty: {out_dir}. Use a new RUN_NAME or --force.")
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print(f"[exp07] Loading model from {model_path}...", flush=True)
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

    summary: Dict[str, Any] = {"run_name": exp_name, "model_path": model_path, "part": part}

    if part in ("all", "ch3189_swap"):
        summary["ch3189_swap"] = _run_ch3189_swap(model, tokenizer, config, out_dir)

    if part in ("all", "sample_curve", "lambda_sweep"):
        v2_dir = Path(os.environ.get("V2_SPLITS_DIR") or config["data"]["v2_splits_dir"])
        cal_raw = _load_jsonl_prompts(v2_dir / "calibration.jsonl")
        val_limit = int(config["data"].get("val_prompt_limit", 48))
        val_raw = _load_jsonl_prompts(v2_dir / "validation.jsonl", limit=val_limit)

        use_chat = bool(config["data"].get("use_chat_template", True))
        max_prompt_len = int(config["data"].get("max_prompt_len", 384))
        ref_new_tokens = int(config["data"].get("reference_new_tokens", 32))

        cal_prompts = _format_prompts(tokenizer, cal_raw, use_chat)
        val_prompts = _format_prompts(tokenizer, val_raw, use_chat)

        # Tokenize calibration prompts once (compact list of 1D/2D CPU int tensors)
        cal_encoded = [
            tokenizer(p, return_tensors="pt", truncation=True, max_length=max_prompt_len)["input_ids"]
            for p in cal_prompts
        ]

        print(f"[exp07] Building A0 validation references ({len(val_prompts)} prompts)...", flush=True)
        val_seqs = _build_eval_sequences(model, tokenizer, val_prompts, max_prompt_len, ref_new_tokens)

        layer_groups = config["experiment"]["layer_groups"]
        tracked_layers = sorted(set(l for g in layer_groups for l in g["layers"]))
        token_budgets = sorted(int(b) for b in config["experiment"]["token_budgets"])
        max_budget = token_budgets[-1]
        ridge_lambda = float(config["experiment"].get("ridge_lambda", 1e-2))
        asvd_damp = float(config["experiment"].get("asvd_damp", 1e-4))

        a0_val, ref_val_logits, ref_val_ffn = _evaluate_model_against_ref(model, tracked_layers, val_seqs, None, None)
        summary["a0_val"] = a0_val
        print(f"[exp07] A0 Validation PPL={a0_val['ppl']}", flush=True)

        # Allocate streaming O(1) Gram accumulators on CPU FP32 (moved to GPU per solve)
        G_X = {l: torch.zeros((d_model, d_model), dtype=torch.float32) for l in tracked_layers}
        G_H = {l: torch.zeros((d_ff, d_ff), dtype=torch.float32) for l in tracked_layers}
        C_HY = {l: torch.zeros((d_ff, d_model), dtype=torch.float32) for l in tracked_layers}

        handles = []
        for l in tracked_layers:
            def make_x(idx: int):
                def hook(_m, inputs):
                    x = inputs[0].detach().reshape(-1, d_model).float()
                    G_X[idx].add_((x.T @ x).cpu())
                return hook

            def make_h(idx: int):
                def hook(_m, inputs, output):
                    h = inputs[0].detach().reshape(-1, d_ff).float()
                    y = output.detach().reshape(-1, d_model).float()
                    G_H[idx].add_((h.T @ h).cpu())
                    C_HY[idx].add_((h.T @ y).cpu())
                return hook

            handles.append(layers[l].mlp.gate_proj.register_forward_pre_hook(make_x(l)))
            handles.append(layers[l].mlp.down_proj.register_forward_hook(make_h(l)))

        sample_rows: List[Dict[str, Any]] = []
        streamed_batches: List[torch.Tensor] = []
        cum_tokens = 0
        budget_idx = 0

        def eval_at_budget(budget_toks: int) -> None:
            print(f"\n[exp07] === Evaluating at T_cal={cum_tokens} (target {budget_toks}) ===", flush=True)
            # Compute SI-RMS rankings from diag(G_H)
            rms_ranks = {}
            for l in tracked_layers:
                cn = layers[l].mlp.down_proj.weight.detach().float().norm(dim=0).cpu()
                rms_si = torch.sqrt(torch.clamp(G_H[l].diagonal() / max(cum_tokens, 1), min=0.0)) * cn
                rms_ranks[l] = torch.argsort(rms_si, descending=True).tolist()

            for grp in layer_groups:
                g_name = grp["name"]
                g_layers = [int(x) for x in grp["layers"]]
                g_rates = [float(x) for x in grp["reduction_pcts"]]
                ref_val_g = {l: ref_val_ffn[l] for l in g_layers}

                for pct in g_rates:
                    k_keep = equal_param_channels(d_ff, pct)
                    r_low = equal_param_rank(d_ff, d_model, pct)

                    for method in ("M1_rms_ridge", "M3_asvd_orig", "M3_asvd_coupled"):
                        with restore_mlp_weights(layers, g_layers) as backup:
                            with torch.no_grad():
                                for l in g_layers:
                                    wg_o, wu_o, wd_o = backup[l]
                                    mlp = layers[l].mlp
                                    if method == "M1_rms_ridge":
                                        keep = sorted(rms_ranks[l][:k_keep])
                                        w_sub, _ = solve_ridge_from_gram(
                                            G_H[l].to(device), C_HY[l].to(device), wd_o, keep, ridge_lambda=ridge_lambda
                                        )
                                        mlp.down_proj.weight.zero_()
                                        mlp.down_proj.weight[:, keep] = w_sub.to(wd_o.dtype)
                                    elif method == "M3_asvd_orig":
                                        gx_d = G_X[l].to(device)
                                        gh_d = G_H[l].to(device)
                                        mlp.gate_proj.weight.copy_(whitened_asvd_from_gram(wg_o, gx_d, cum_tokens, r_low, damp=asvd_damp).to(wg_o.dtype))
                                        mlp.up_proj.weight.copy_(whitened_asvd_from_gram(wu_o, gx_d, cum_tokens, r_low, damp=asvd_damp).to(wu_o.dtype))
                                        mlp.down_proj.weight.copy_(whitened_asvd_from_gram(wd_o, gh_d, cum_tokens, r_low, damp=asvd_damp).to(wd_o.dtype))
                                    elif method == "M3_asvd_coupled":
                                        gx_d = G_X[l].to(device)
                                        wg_c = whitened_asvd_from_gram(wg_o, gx_d, cum_tokens, r_low, damp=asvd_damp).to(wg_o.dtype)
                                        wu_c = whitened_asvd_from_gram(wu_o, gx_d, cum_tokens, r_low, damp=asvd_damp).to(wu_o.dtype)
                                        # Temporarily pause outer hooks while streaming coupled H_tilde
                                        G_Ht, C_HtY, n_ht = _stream_coupled_down_gram(model, l, wg_c, wu_c, streamed_batches, device)
                                        wd_c = coupled_rrr_from_gram(G_Ht, C_HtY, n_ht, r_low, damp=asvd_damp).to(wd_o.dtype)
                                        mlp.gate_proj.weight.copy_(wg_c)
                                        mlp.up_proj.weight.copy_(wu_c)
                                        mlp.down_proj.weight.copy_(wd_c)

                            val_m, _, _ = _evaluate_model_against_ref(model, g_layers, val_seqs, ref_val_logits, ref_val_g)

                        row = {
                            "target_tokens": budget_toks,
                            "actual_tokens": cum_tokens,
                            "layer_group": g_name,
                            "layers": ",".join(str(x) for x in g_layers),
                            "reduction_pct": pct,
                            "method": method,
                            "val_e_ffn": val_m["mean_e_ffn"],
                            "val_ffn_cos": val_m["mean_ffn_cosine"],
                            "val_kl": val_m["logits_kl"],
                            "val_ppl": val_m["ppl"],
                            "val_top1": val_m["top1_agreement"],
                        }
                        sample_rows.append(row)
                        print(
                            f"  T={cum_tokens:5d} | {g_name:14s} p{int(pct):2d} {method:16s} | "
                            f"E_FFN={row['val_e_ffn']:.4f} Cos={row['val_ffn_cos']:.4f} "
                            f"KL={row['val_kl']:.5f} PPL={row['val_ppl']:.3f} Top1={row['val_top1']:.2%}",
                            flush=True,
                        )

        try:
            with torch.no_grad():
                for ids in cal_encoded:
                    _ = model.model(input_ids=ids.to(device), use_cache=False)
                    streamed_batches.append(ids)
                    cum_tokens += int(ids.numel())

                    if budget_idx < len(token_budgets) and cum_tokens >= token_budgets[budget_idx]:
                        # Remove streaming hooks before eval so eval doesn't pollute G_X/G_H!
                        for h in handles:
                            h.remove()
                        handles.clear()
                        if part in ("all", "sample_curve"):
                            eval_at_budget(token_budgets[budget_idx])
                        budget_idx += 1
                        if budget_idx >= len(token_budgets):
                            break
                        # Re-attach streaming hooks to continue accumulating to next budget
                        for l in tracked_layers:
                            def make_x2(idx: int):
                                def hook(_m, inputs):
                                    x = inputs[0].detach().reshape(-1, d_model).float()
                                    G_X[idx].add_((x.T @ x).cpu())
                                return hook
                            def make_h2(idx: int):
                                def hook(_m, inputs, output):
                                    h = inputs[0].detach().reshape(-1, d_ff).float()
                                    y = output.detach().reshape(-1, d_model).float()
                                    G_H[idx].add_((h.T @ h).cpu())
                                    C_HY[idx].add_((h.T @ y).cpu())
                                return hook
                            handles.append(layers[l].mlp.gate_proj.register_forward_pre_hook(make_x2(l)))
                            handles.append(layers[l].mlp.down_proj.register_forward_hook(make_h2(l)))

                # If corpus ended before last target budget, still run final evaluation once
                if budget_idx < len(token_budgets) and cum_tokens > 0:
                    for h in handles:
                        h.remove()
                    handles.clear()
                    if part in ("all", "sample_curve"):
                        eval_at_budget(token_budgets[budget_idx])
        finally:
            for h in handles:
                h.remove()

        if sample_rows:
            with (out_dir / "exp07_sample_curve.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(sample_rows[0].keys()))
                writer.writeheader()
                writer.writerows(sample_rows)
            summary["sample_curve"] = sample_rows

        # Part 2: Lambda / damp sweep at full streamed token count on L21@35%
        if part in ("all", "lambda_sweep") and 21 in tracked_layers:
            print(f"\n[exp07] === Lambda / Damp Sweep on L21@35% at T_cal={cum_tokens} ===", flush=True)
            l = 21
            pct = 35.0
            k_keep = equal_param_channels(d_ff, pct)
            r_low = equal_param_rank(d_ff, d_model, pct)
            cn = layers[l].mlp.down_proj.weight.detach().float().norm(dim=0).cpu()
            rms_si = torch.sqrt(torch.clamp(G_H[l].diagonal() / max(cum_tokens, 1), min=0.0)) * cn
            keep = sorted(torch.argsort(rms_si, descending=True).tolist()[:k_keep])
            ref_val_l21 = {l: ref_val_ffn[l]}

            sweep_rows: List[Dict[str, Any]] = []
            for lam in config["experiment"].get("lambda_grid", [1e-4, 1e-3, 1e-2, 1e-1, 1.0]):
                with restore_mlp_weights(layers, [l]) as backup:
                    _, _, wd_o = backup[l]
                    with torch.no_grad():
                        w_sub, eff_lam = solve_ridge_from_gram(G_H[l].to(device), C_HY[l].to(device), wd_o, keep, ridge_lambda=float(lam))
                        layers[l].mlp.down_proj.weight.zero_()
                        layers[l].mlp.down_proj.weight[:, keep] = w_sub.to(wd_o.dtype)
                    val_m, _, _ = _evaluate_model_against_ref(model, [l], val_seqs, ref_val_logits, ref_val_l21)
                row = {"method": "M1_rms_ridge", "param": float(lam), "val_e_ffn": val_m["mean_e_ffn"], "val_kl": val_m["logits_kl"], "val_ppl": val_m["ppl"], "val_top1": val_m["top1_agreement"]}
                sweep_rows.append(row)
                print(f"  M1_rms_ridge     lam={lam:7.1e} | E_FFN={row['val_e_ffn']:.4f} KL={row['val_kl']:.5f} Top1={row['val_top1']:.2%}", flush=True)

            for damp in config["experiment"].get("damp_grid", [1e-5, 1e-4, 1e-3, 1e-2]):
                with restore_mlp_weights(layers, [l]) as backup:
                    wg_o, wu_o, wd_o = backup[l]
                    with torch.no_grad():
                        gx_d = G_X[l].to(device)
                        wg_c = whitened_asvd_from_gram(wg_o, gx_d, cum_tokens, r_low, damp=float(damp)).to(wg_o.dtype)
                        wu_c = whitened_asvd_from_gram(wu_o, gx_d, cum_tokens, r_low, damp=float(damp)).to(wu_o.dtype)
                        G_Ht, C_HtY, n_ht = _stream_coupled_down_gram(model, l, wg_c, wu_c, streamed_batches, device)
                        wd_c = coupled_rrr_from_gram(G_Ht, C_HtY, n_ht, r_low, damp=float(damp)).to(wd_o.dtype)
                        layers[l].mlp.gate_proj.weight.copy_(wg_c)
                        layers[l].mlp.up_proj.weight.copy_(wu_c)
                        layers[l].mlp.down_proj.weight.copy_(wd_c)
                    val_m, _, _ = _evaluate_model_against_ref(model, [l], val_seqs, ref_val_logits, ref_val_l21)
                row = {"method": "M3_asvd_coupled", "param": float(damp), "val_e_ffn": val_m["mean_e_ffn"], "val_kl": val_m["logits_kl"], "val_ppl": val_m["ppl"], "val_top1": val_m["top1_agreement"]}
                sweep_rows.append(row)
                print(f"  M3_asvd_coupled  damp={damp:6.1e} | E_FFN={row['val_e_ffn']:.4f} KL={row['val_kl']:.5f} Top1={row['val_top1']:.2%}", flush=True)

            with (out_dir / "exp07_lambda_sweep.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(sweep_rows[0].keys()))
                writer.writeheader()
                writer.writerows(sweep_rows)
            summary["lambda_sweep"] = sweep_rows

    summary["elapsed_sec"] = round(time.time() - t0, 2)
    with (out_dir / "exp07_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[exp07] Completed in {summary['elapsed_sec']}s -> {out_dir}", flush=True)
    return out_dir


def main() -> None:
    import yaml

    parser = argparse.ArgumentParser(description="Exp-07: Streaming O(1)-memory full-rank mid-layer study & L2 ch3189 swap")
    parser.add_argument("--config", default="configs/exp07_fullrank_3b.yaml")
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--part", choices=["all", "sample_curve", "lambda_sweep", "ch3189_swap"], default="all")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.dry_run:
        print("Config:", args.config, "Part:", args.part)
        print("Token budgets:", cfg["experiment"]["token_budgets"])
        print("Layer groups:", [(g["name"], g["layers"], g["reduction_pcts"]) for g in cfg["experiment"]["layer_groups"]])
        print("ch3189 seeds:", cfg["ch3189_swap"]["seeds"])
        return

    run_exp07(cfg, model_dir=args.model_dir, run_name=args.run_name, part=args.part, force=args.force)


if __name__ == "__main__":
    main()
