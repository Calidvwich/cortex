"""Route A: Reversible functional ablation & closed-form ridge calibration on shallow layers (Layer 1-4).

Evaluates A0-A6 on both known domains (calibration/val) and strictly held-out unseen tasks,
including autoregressive generation tokens (not just prompt prefill):
  - A0: Original unmasked model (reference)
  - A1: Random channel masking (same keep budget as L1-K99)
  - A2: Raw mean |a_i| top-k
  - A3: Scale-invariant mean contribution E[|a_i| * ||W_d[:,i]||_2] top-k
  - A4: Scale-invariant RMS contribution sqrt(E[(|a_i| * ||W_d[:,i]||_2)^2]) top-k
  - A5: RMS top-k union low-frequency high-Max protection (top-1% max contribution)
  - A6: A4 (RMS top-k) + closed-form ridge calibration of down_proj toward residual error
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import yaml

from src.analysis.redundancy_probe import effective_energy_counts, load_domain_probes


def solve_ridge_down_proj(H_sub, Y_target, W_sub_orig, ridge_lambda: float = 1e-2, *, return_lambda=False):
    """Closed-form ridge-calibrated down_proj submatrix [hidden, k].

    Solves:
      min_{dW} || H_sub @ dW^T - (Y_target - H_sub @ W_sub_orig^T) ||_F^2 + lambda || dW ||_F^2
    where H_sub: [T, k], Y_target: [T, hidden], W_sub_orig: [hidden, k].
    Regularizing toward W_sub_orig prevents overfitting when T is moderate.
    """
    import torch

    H = H_sub.float()
    Y = Y_target.float()
    W0 = W_sub_orig.float()
    residual = Y - H @ W0.T  # [T, hidden]

    k = H.shape[1]
    gram = H.T @ H  # [k, k]
    # Scale lambda relative to mean diagonal energy for layer-scale stability
    diag_mean = float(gram.diagonal().mean().item())
    eff_lambda = max(ridge_lambda * max(diag_mean, 1e-6), 1e-6)
    gram.diagonal().add_(eff_lambda)

    rhs = H.T @ residual  # [k, hidden]
    dW_T = torch.linalg.solve(gram, rhs)  # [k, hidden]
    calibrated = W0 + dW_T.T
    return (calibrated, eff_lambda) if return_lambda else calibrated


def _flatten_prompts(domain_dict: Dict[str, List[str]], max_per_domain: int | None = None) -> List[str]:
    out: List[str] = []
    for _dom, prompts in domain_dict.items():
        items = prompts[:max_per_domain] if max_per_domain else prompts
        out.extend(items)
    return out


def _build_eval_sequences(
    model,
    tokenizer,
    prompts: Sequence[str],
    max_prompt_len: int,
    gen_new_tokens: int,
) -> List[Any]:
    """Generate short A0 continuations so evaluation covers both prefill and generation tokens."""
    import torch

    device = next(model.parameters()).device
    seqs = []
    with torch.no_grad():
        for p in prompts:
            enc = tokenizer(p, return_tensors="pt", truncation=True, max_length=max_prompt_len)
            input_ids = enc["input_ids"].to(device)
            if gen_new_tokens > 0:
                gen = model.generate(
                    input_ids=input_ids,
                    max_new_tokens=gen_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
                seqs.append(gen.detach().cpu())
            else:
                seqs.append(input_ids.detach().cpu())
    return seqs


def _evaluate_model_against_ref(
    model,
    target_layers: Sequence[int],
    seqs: Sequence[Any],
    ref_logits_list: Sequence[Any] | None,
    ref_ffn_outs: Dict[int, List[Any]] | None,
) -> Tuple[Dict[str, Any], List[Any], Dict[int, List[Any]]]:
    """Evaluate PPL, Logits KL, Top-1 agreement, and per-layer FFN E_FFN & cosine."""
    import torch
    import torch.nn.functional as F

    device = next(model.parameters()).device
    layers = model.model.layers

    ffn_err_sq = {l: 0.0 for l in target_layers}
    ffn_ref_sq = {l: 0.0 for l in target_layers}
    ffn_cos_sum = {l: 0.0 for l in target_layers}
    ffn_tok_cnt = {l: 0 for l in target_layers}

    captured_ffn: Dict[int, List[Any]] = {l: [] for l in target_layers}
    captured_logits: List[Any] = []
    current_seq_idx = [0]
    handles = []

    def make_hook(layer_idx: int):
        def hook(_m, _inp, output):
            y = output.detach().float().reshape(-1, output.shape[-1])
            if ref_ffn_outs is None:
                captured_ffn[layer_idx].append(y.cpu())
            else:
                y_ref = ref_ffn_outs[layer_idx][current_seq_idx[0]].to(y.device)
                diff = y - y_ref
                ffn_err_sq[layer_idx] += float((diff * diff).sum().item())
                ffn_ref_sq[layer_idx] += float((y_ref * y_ref).sum().item())
                ffn_cos_sum[layer_idx] += float(F.cosine_similarity(y, y_ref, dim=-1).sum().item())
                ffn_tok_cnt[layer_idx] += int(y.shape[0])

        return hook

    for l in target_layers:
        handles.append(layers[l].mlp.down_proj.register_forward_hook(make_hook(l)))

    total_nll = 0.0
    total_pred_tokens = 0
    total_kl = 0.0
    total_top1_match = 0
    total_kl_tokens = 0

    try:
        with torch.no_grad():
            for idx, input_ids_cpu in enumerate(seqs):
                current_seq_idx[0] = idx
                input_ids = input_ids_cpu.to(device)
                out = model(input_ids=input_ids, use_cache=False)
                logits = out.logits.float()  # [1, T, V]

                # Teacher-forcing NLL
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = input_ids[:, 1:].contiguous()
                nll = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    reduction="sum",
                )
                total_nll += float(nll.item())
                total_pred_tokens += int(shift_labels.numel())

                if ref_logits_list is None:
                    captured_logits.append(logits.half().cpu())
                else:
                    ref_l = ref_logits_list[idx].to(device).float()
                    p_ref = F.softmax(ref_l, dim=-1)
                    log_p_ref = F.log_softmax(ref_l, dim=-1)
                    log_p_cand = F.log_softmax(logits, dim=-1)
                    kl = (p_ref * (log_p_ref - log_p_cand)).sum(dim=-1)
                    total_kl += float(kl.sum().item())
                    match = (ref_l.argmax(dim=-1) == logits.argmax(dim=-1)).sum().item()
                    total_top1_match += int(match)
                    total_kl_tokens += int(kl.numel())
    finally:
        for h in handles:
            h.remove()

    mean_nll = total_nll / max(total_pred_tokens, 1)
    ppl = math.exp(min(mean_nll, 50.0))

    per_layer = {}
    for l in target_layers:
        if ref_ffn_outs is None:
            per_layer[l] = {"e_ffn": 0.0, "cosine": 1.0}
        else:
            per_layer[l] = {
                "e_ffn": ffn_err_sq[l] / max(ffn_ref_sq[l], 1e-12),
                "cosine": ffn_cos_sum[l] / max(ffn_tok_cnt[l], 1),
            }

    metrics = {
        "ppl": round(ppl, 4),
        "logits_kl": round(total_kl / max(total_kl_tokens, 1), 6) if ref_logits_list is not None else 0.0,
        "top1_agreement": round(total_top1_match / max(total_kl_tokens, 1), 6) if ref_logits_list is not None else 1.0,
        "mean_e_ffn": round(sum(v["e_ffn"] for v in per_layer.values()) / max(len(per_layer), 1), 6),
        "mean_ffn_cosine": round(sum(v["cosine"] for v in per_layer.values()) / max(len(per_layer), 1), 6),
        "per_layer": {str(k): {mk: round(mv, 6) for mk, mv in v.items()} for k, v in per_layer.items()},
    }
    return metrics, captured_logits, captured_ffn


def run_route_a(config: Dict[str, Any], model_dir: str | None, run_name: str | None, force: bool = False) -> Path:
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_path = model_dir or os.environ.get("MODEL_DIR") or config["model"]["path"]
    exp_name = run_name or os.environ.get("RUN_NAME") or config["experiment"]["name"]
    out_root = Path(os.environ.get("RUNS_ROOT") or config["output"]["root_dir"])
    out_dir = out_root / exp_name

    if out_dir.exists() and any(out_dir.iterdir()) and not force:
        raise RuntimeError(f"Output directory is non-empty: {out_dir}. Use a new RUN_NAME or --force.")
    out_dir.mkdir(parents=True, exist_ok=True)

    target_layers = [int(x) for x in config["ablation"]["target_layers"]]
    k_target_frac = float(config["ablation"].get("k_energy_fraction", 0.99))
    max_protect_frac = float(config["ablation"].get("low_freq_max_protect_frac", 0.01))
    ridge_lambda = float(config["ablation"].get("ridge_lambda", 1e-2))
    seed = int(config["experiment"].get("seed", 2026))
    gen_new_tokens = int(config["ablation"].get("gen_new_tokens", 32))
    max_prompt_len = int(config["ablation"].get("max_prompt_len", 256))

    cal_prompts = _flatten_prompts(load_domain_probes(Path(config["data"]["calibration_path"])))
    heldout_prompts = _flatten_prompts(load_domain_probes(Path(config["data"]["heldout_path"])))

    dtype_name = config["model"].get("dtype", "bfloat16").lower()
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[dtype_name]

    t0 = time.time()
    print(f"[route_a] Loading model from {model_path}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype, device_map="auto")
    model.eval()

    layers = model.model.layers
    d_ff = int(layers[0].mlp.down_proj.in_features)
    total_layers = len(layers)

    # Build evaluation sequences (prompt + A0 generated tokens)
    print(f"[route_a] Generating A0 rollout sequences (cal={len(cal_prompts)}, heldout={len(heldout_prompts)}, new_tokens={gen_new_tokens})...", flush=True)
    cal_seqs = _build_eval_sequences(model, tokenizer, cal_prompts, max_prompt_len, gen_new_tokens)
    heldout_seqs = _build_eval_sequences(model, tokenizer, heldout_prompts, max_prompt_len, gen_new_tokens)

    # Collect calibration statistics + (H, Y) for target layers ONLY on cal_seqs
    print(f"[route_a] Collecting calibration stats & (H, Y) on target layers {target_layers}...", flush=True)
    col_norms = {l: layers[l].mlp.down_proj.weight.detach().float().norm(dim=0) for l in target_layers}
    raw_abs_sum = {l: torch.zeros(d_ff, dtype=torch.float64) for l in target_layers}
    si_sum = {l: torch.zeros(d_ff, dtype=torch.float64) for l in target_layers}
    si_sq_sum = {l: torch.zeros(d_ff, dtype=torch.float64) for l in target_layers}
    si_max = {l: torch.zeros(d_ff, dtype=torch.float64) for l in target_layers}
    tok_cnt = {l: 0 for l in target_layers}
    H_store: Dict[int, List[torch.Tensor]] = {l: [] for l in target_layers}
    Y_store: Dict[int, List[torch.Tensor]] = {l: [] for l in target_layers}

    cal_handles = []

    def make_cal_hook(layer_idx: int):
        cn = col_norms[layer_idx]

        def hook(_m, inputs, output):
            h = inputs[0].detach().float().reshape(-1, d_ff)
            y = output.detach().float().reshape(-1, output.shape[-1])
            a = h.abs()
            c = a * cn.to(a.device).unsqueeze(0)

            raw_abs_sum[layer_idx] += a.sum(dim=0).double().cpu()
            si_sum[layer_idx] += c.sum(dim=0).double().cpu()
            si_sq_sum[layer_idx] += (c * c).sum(dim=0).double().cpu()
            si_max[layer_idx] = torch.maximum(si_max[layer_idx], c.max(dim=0).values.double().cpu())
            tok_cnt[layer_idx] += int(h.shape[0])

            H_store[layer_idx].append(h.half().cpu())
            Y_store[layer_idx].append(y.half().cpu())

        return hook

    for l in target_layers:
        cal_handles.append(layers[l].mlp.down_proj.register_forward_hook(make_cal_hook(l)))

    device = next(model.parameters()).device
    try:
        with torch.no_grad():
            for seq in cal_seqs:
                _ = model(input_ids=seq.to(device), use_cache=False)
    finally:
        for h in cal_handles:
            h.remove()

    # Compute per-layer K99 budgets & channel keep masks for A1-A5
    rng = np.random.default_rng(seed)
    budgets: Dict[int, int] = {}
    keep_indices: Dict[str, Dict[int, List[int]]] = {g: {} for g in ("A1_random", "A2_raw_abs", "A3_si_mean", "A4_si_rms", "A5_rms_plus_max")}

    for l in target_layers:
        n_tok = max(tok_cnt[l], 1)
        mean_raw = (raw_abs_sum[l] / n_tok).numpy()
        mean_si = (si_sum[l] / n_tok).numpy()
        rms_si = np.sqrt((si_sq_sum[l] / n_tok).numpy())
        max_si = si_max[l].numpy()

        k_key = f"k{int(round(k_target_frac * 100))}"
        k_l = effective_energy_counts(mean_si, [k_target_frac])[k_key]
        budgets[l] = k_l

        keep_indices["A1_random"][l] = sorted(rng.choice(d_ff, size=k_l, replace=False).tolist())
        keep_indices["A2_raw_abs"][l] = sorted(np.argsort(mean_raw)[::-1][:k_l].tolist())
        keep_indices["A3_si_mean"][l] = sorted(np.argsort(mean_si)[::-1][:k_l].tolist())
        keep_indices["A4_si_rms"][l] = sorted(np.argsort(rms_si)[::-1][:k_l].tolist())

        # A5: RMS top-k union top-max_protect_frac channels (protects low-freq high-impact channels)
        n_max_prot = max(1, int(round(d_ff * max_protect_frac)))
        top_max = set(np.argsort(max_si)[::-1][:n_max_prot].tolist())
        union_idx = sorted(set(keep_indices["A4_si_rms"][l]).union(top_max))
        keep_indices["A5_rms_plus_max"][l] = union_idx

    # Reference evaluation A0
    print("[route_a] Evaluating A0 (original reference)...", flush=True)
    a0_cal, ref_cal_logits, ref_cal_ffn = _evaluate_model_against_ref(model, target_layers, cal_seqs, None, None)
    a0_held, ref_held_logits, ref_held_ffn = _evaluate_model_against_ref(model, target_layers, heldout_seqs, None, None)

    results = {
        "A0_original": {
            "kept_channels": {str(l): d_ff for l in target_layers},
            "target_ffn_reduction_pct": 0.0,
            "global_ffn_reduction_pct": 0.0,
            "cal": a0_cal,
            "heldout": a0_held,
        }
    }

    # Backup original down_proj weights for target layers
    orig_down_weights = {l: layers[l].mlp.down_proj.weight.detach().clone() for l in target_layers}

    def eval_group(group_name: str, idx_map: Dict[int, List[int]], do_ridge: bool = False) -> None:
        print(f"[route_a] Evaluating {group_name} (ridge={do_ridge})...", flush=True)
        total_kept = sum(len(idx_map[l]) for l in target_layers)
        target_total = len(target_layers) * d_ff
        global_total = total_layers * d_ff

        try:
            with torch.no_grad():
                for l in target_layers:
                    keep = idx_map[l]
                    w_orig = orig_down_weights[l]
                    w_new = torch.zeros_like(w_orig)
                    if do_ridge:
                        H_all = torch.cat(H_store[l], dim=0)[:, keep].to(w_orig.device)
                        Y_all = torch.cat(Y_store[l], dim=0).to(w_orig.device)
                        W_sub_cal = solve_ridge_down_proj(H_all, Y_all, w_orig[:, keep], ridge_lambda=ridge_lambda)
                        w_new[:, keep] = W_sub_cal.to(w_orig.dtype)
                    else:
                        w_new[:, keep] = w_orig[:, keep]
                    layers[l].mlp.down_proj.weight.copy_(w_new)

            cal_m, _, _ = _evaluate_model_against_ref(model, target_layers, cal_seqs, ref_cal_logits, ref_cal_ffn)
            held_m, _, _ = _evaluate_model_against_ref(model, target_layers, heldout_seqs, ref_held_logits, ref_held_ffn)
            results[group_name] = {
                "kept_channels": {str(l): len(idx_map[l]) for l in target_layers},
                "target_ffn_reduction_pct": round((1.0 - total_kept / target_total) * 100.0, 2),
                "global_ffn_reduction_pct": round(((target_total - total_kept) / global_total) * 100.0, 2),
                "cal": cal_m,
                "heldout": held_m,
            }
        finally:
            # Always restore exact original weights (100% reversible)
            with torch.no_grad():
                for l in target_layers:
                    layers[l].mlp.down_proj.weight.copy_(orig_down_weights[l])

    for g in ("A1_random", "A2_raw_abs", "A3_si_mean", "A4_si_rms", "A5_rms_plus_max"):
        eval_group(g, keep_indices[g], do_ridge=False)

    eval_group("A6_rms_ridge_cal", keep_indices["A4_si_rms"], do_ridge=True)

    # Save comparison CSV
    rows = []
    for gname, gdata in results.items():
        rows.append(
            {
                "group": gname,
                "target_ffn_reduction_pct": gdata["target_ffn_reduction_pct"],
                "global_ffn_reduction_pct": gdata["global_ffn_reduction_pct"],
                "cal_e_ffn": gdata["cal"]["mean_e_ffn"],
                "cal_ffn_cos": gdata["cal"]["mean_ffn_cosine"],
                "cal_kl": gdata["cal"]["logits_kl"],
                "cal_ppl": gdata["cal"]["ppl"],
                "cal_top1": gdata["cal"]["top1_agreement"],
                "held_e_ffn": gdata["heldout"]["mean_e_ffn"],
                "held_ffn_cos": gdata["heldout"]["mean_ffn_cosine"],
                "held_kl": gdata["heldout"]["logits_kl"],
                "held_ppl": gdata["heldout"]["ppl"],
                "held_top1": gdata["heldout"]["top1_agreement"],
            }
        )

    csv_path = out_dir / "route_a_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "run_name": exp_name,
        "model_path": model_path,
        "target_layers": target_layers,
        "k99_budgets": {str(k): v for k, v in budgets.items()},
        "elapsed_sec": round(time.time() - t0, 2),
        "results": results,
    }
    with (out_dir / "route_a_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[route_a] Done in {summary['elapsed_sec']}s -> {out_dir}", flush=True)
    for r in rows:
        print(
            f"  {r['group']:18s} | red={r['target_ffn_reduction_pct']:5.2f}% | "
            f"CAL: E_FFN={r['cal_e_ffn']:.4f}, KL={r['cal_kl']:.4f}, PPL={r['cal_ppl']:.2f}, Top1={r['cal_top1']:.4f} | "
            f"HELD: E_FFN={r['held_e_ffn']:.4f}, KL={r['held_kl']:.4f}, PPL={r['held_ppl']:.2f}, Top1={r['held_top1']:.4f}",
            flush=True,
        )
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Route A: Reversible shallow-layer ablation & ridge calibration")
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    parser.add_argument("--model-dir", default=None, help="Override model directory")
    parser.add_argument("--run-name", default=None, help="Override run name")
    parser.add_argument("--force", action="store_true", help="Allow overwriting non-empty run dir")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    run_route_a(cfg, model_dir=args.model_dir, run_name=args.run_name, force=args.force)


if __name__ == "__main__":
    main()
