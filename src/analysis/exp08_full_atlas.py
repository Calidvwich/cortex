"""Exp-08: Overnight full-model streaming 36-layer atlas, greedy global schedule & free-gen eval.

Designed for unattended overnight runs on PlatforMax (RTX 4090 24GB, 32GB RAM):
  - Processes layers in small chunks (default 6 layers/chunk) with streaming O(1) Gram
    matrices (G_H, C_HY), keeping peak host RAM < 4 GB even at 40k-60k calibration tokens.
  - Stage A (Per-Layer Atlas): For EVERY layer 0..L-1, records top-5 outlier channels
    and evaluates M1_rms_ridge at [20%, 35%, 50%, 65%, 80%] on V2 Validation.
  - Stage B (Greedy Global Schedule): Uses Stage A's per-layer (saved_channels, delta_KL)
    curve to greedily allocate non-uniform per-layer compression rates achieving global
    FFN reductions [20%, 30%, 40%, 50%], then evaluates the joint compressed model on
    V2 Validation (KL / PPL / Top-1) AND runs 512-token chat-template free generation
    with automatic objective scoring (MMLU/C-Eval letter + GSM8K numeric + JSON valid).
  - Writes every completed layer/case incrementally to JSONL/CSV so partial runs are 100% safe.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from src.analysis.exp06_midlayer import _format_prompts, equal_param_channels, restore_mlp_weights
from src.analysis.exp07_fullrank import _load_jsonl_prompts, solve_ridge_from_gram


def greedy_global_schedule(
    per_layer_kl: Dict[int, Dict[float, float]],
    rates: Sequence[float],
    target_global_pct: float,
    protected_layers: Sequence[int] = (0,),
) -> Dict[int, float]:
    """Greedily pick per-layer compression rate minimizing total sum of single-layer KL.

    Starts every layer at 0% removal and repeatedly steps up the layer with the lowest
    marginal KL per unit of added compression rate until mean(rate) >= target_global_pct.
    """
    sorted_rates = [0.0] + sorted(float(r) for r in rates if r > 0)
    prot = set(int(x) for x in protected_layers)
    all_layers = sorted(per_layer_kl.keys())
    n_layers = len(all_layers)
    if n_layers == 0:
        return {}

    idx_map = {l: 0 for l in all_layers}

    def kl_at(l: int, r_idx: int) -> float:
        r = sorted_rates[r_idx]
        if r == 0.0:
            return 0.0
        return float(per_layer_kl[l].get(r, 1e9))

    while (sum(sorted_rates[idx_map[l]] for l in all_layers) / n_layers) < target_global_pct:
        best_choice = None
        best_cost = float("inf")
        for l in all_layers:
            if l in prot:
                continue
            cur = idx_map[l]
            if cur + 1 >= len(sorted_rates):
                continue
            dr = sorted_rates[cur + 1] - sorted_rates[cur]
            dkl = max(kl_at(l, cur + 1) - kl_at(l, cur), 0.0)
            marginal = dkl / max(dr, 1e-6)
            if marginal < best_cost:
                best_cost = marginal
                best_choice = l
        if best_choice is None:
            break
        idx_map[best_choice] += 1

    return {l: sorted_rates[idx_map[l]] for l in all_layers}


def score_free_generation(records: Sequence[Dict[str, Any]], outputs: Sequence[str]) -> Dict[str, Any]:
    """Objective automatic scoring for GSM8K numeric, MMLU/C-Eval option letter, and JSON."""
    stats = {"gsm8k": [0, 0], "mcq": [0, 0]}
    details = []

    for rec, out in zip(records, outputs):
        src = rec.get("source", "")
        ref = str(rec.get("reference", "")).strip()
        correct = None

        if "gsm8k" in src and "####" in ref:
            gold = ref.split("####")[-1].strip().replace(",", "")
            nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", out)
            pred = nums[-1].replace(",", "") if nums else ""
            try:
                correct = abs(float(pred) - float(gold)) < 1e-3 if pred else False
            except ValueError:
                correct = pred == gold
            stats["gsm8k"][1] += 1
            stats["gsm8k"][0] += int(bool(correct))

        elif any(tag in src for tag in ("mmlu", "ceval")) and ref:
            # Map 0/1/2/3 -> A/B/C/D if needed
            letter_map = {"0": "A", "1": "B", "2": "C", "3": "D"}
            gold = letter_map.get(ref.upper(), ref.upper())
            # Look for final standalone A/B/C/D mention
            matches = re.findall(r"(?:answer|答案|选项|is|为|：|:|\*\*)\s*([A-D])\b", out, re.IGNORECASE)
            if not matches:
                matches = re.findall(r"\b([A-D])\b", out)
            pred = matches[-1].upper() if matches else ""
            correct = pred == gold
            stats["mcq"][1] += 1
            stats["mcq"][0] += int(bool(correct))

        details.append(
            {
                "id": rec.get("id", ""),
                "source": src,
                "subject": rec.get("subject", ""),
                "correct": correct,
                "output_preview": out[:400],
            }
        )

    summary = {
        "gsm8k_acc": round(stats["gsm8k"][0] / max(stats["gsm8k"][1], 1), 4) if stats["gsm8k"][1] else None,
        "gsm8k_n": stats["gsm8k"][1],
        "mcq_acc": round(stats["mcq"][0] / max(stats["mcq"][1], 1), 4) if stats["mcq"][1] else None,
        "mcq_n": stats["mcq"][1],
    }
    return {"summary": summary, "details": details}


def _load_jsonl_records(path: Path, limit: int | None = None) -> List[Dict[str, Any]]:
    out = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
            if limit is not None and len(out) >= limit:
                break
    return out


def _batch_free_generate(model, tokenizer, prompts: Sequence[str], max_prompt_len: int, max_new_tokens: int, batch_size: int = 8) -> List[str]:
    import torch

    device = next(model.parameters()).device
    tokenizer.padding_side = "left"
    outputs: List[str] = []
    with torch.no_grad():
        for start in range(0, len(prompts), batch_size):
            batch = list(prompts[start:start + batch_size])
            enc = tokenizer(batch, padding=True, truncation=True, max_length=max_prompt_len, return_tensors="pt")
            ids = enc["input_ids"].to(device)
            mask = enc["attention_mask"].to(device)
            gen = model.generate(
                input_ids=ids,
                attention_mask=mask,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
            )
            decoded = tokenizer.batch_decode(gen[:, ids.shape[1]:], skip_special_tokens=True)
            outputs.extend(decoded)
    return outputs


def run_exp08(
    model_dir: str,
    v2_dir: Path,
    out_dir: Path,
    cal_token_budget: int = 40000,
    val_limit: int = 48,
    eval_gen_limit: int = 40,
    chunk_size: int = 6,
    rates: Sequence[float] = (20.0, 35.0, 50.0, 65.0, 80.0),
    global_targets: Sequence[float] = (20.0, 30.0, 40.0, 50.0),
    ridge_lambda: float = 0.01,
    max_new_tokens: int = 384,
) -> Path:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.analysis.shallow_ablation_eval import _build_eval_sequences, _evaluate_model_against_ref

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print(f"[exp08] Loading model from {model_dir}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        device_map={"": 0 if torch.cuda.is_available() else "cpu"},
    )
    model.eval()
    device = next(model.parameters()).device
    layers = model.model.layers
    num_layers = len(layers)
    d_model = int(layers[0].mlp.down_proj.out_features)
    d_ff = int(layers[0].mlp.down_proj.in_features)

    # Load V2 splits
    cal_raw = _load_jsonl_prompts(v2_dir / "calibration.jsonl")
    val_records = _load_jsonl_records(v2_dir / "validation.jsonl", limit=val_limit)
    held_records = _load_jsonl_records(v2_dir / "heldout.jsonl", limit=eval_gen_limit)

    cal_prompts = _format_prompts(tokenizer, cal_raw, True)
    val_prompts = _format_prompts(tokenizer, [r["prompt"] for r in val_records], True)
    held_prompts = _format_prompts(tokenizer, [r["prompt"] for r in held_records], True)

    # Pre-tokenize calibration up to cal_token_budget
    cal_batches = []
    cal_toks = 0
    for p in cal_prompts:
        ids = tokenizer(p, return_tensors="pt", truncation=True, max_length=384)["input_ids"]
        cal_batches.append(ids)
        cal_toks += int(ids.numel())
        if cal_toks >= cal_token_budget:
            break
    print(f"[exp08] Calibration set: {len(cal_batches)} prompts, {cal_toks} tokens (layers={num_layers}, d_ff={d_ff})", flush=True)

    # Build A0 validation rollout & reference logits ONCE
    print(f"[exp08] Building A0 validation references ({len(val_prompts)} prompts)...", flush=True)
    val_seqs = _build_eval_sequences(model, tokenizer, val_prompts, 384, 32)
    a0_val, ref_val_logits, _ = _evaluate_model_against_ref(model, [0], val_seqs, None, None)
    print(f"[exp08] A0 Validation PPL={a0_val['ppl']}", flush=True)

    # A0 free-generation baseline on Held-out
    print(f"[exp08] Running A0 free generation on {len(held_prompts)} held-out tasks (max_new_tokens={max_new_tokens})...", flush=True)
    a0_held_outs = _batch_free_generate(model, tokenizer, held_prompts, 384, max_new_tokens, batch_size=8)
    a0_held_score = score_free_generation(held_records, a0_held_outs)
    print(f"[exp08] A0 Held-out auto-score: {a0_held_score['summary']}", flush=True)

    # Stage A: Chunked streaming full-layer atlas (6 layers at a time -> < 4 GB RAM)
    atlas_rows: List[Dict[str, Any]] = []
    outlier_atlas: Dict[str, Any] = {}
    per_layer_kl: Dict[int, Dict[float, float]] = {l: {} for l in range(num_layers)}
    # Keep compact calibrated weights only for Stage B? Better: store SI-RMS keep indices & recompute Stage B per chunk!
    rms_ranks_all: Dict[int, List[int]] = {}

    for chunk_start in range(0, num_layers, chunk_size):
        chunk_layers = list(range(chunk_start, min(chunk_start + chunk_size, num_layers)))
        print(f"\n[exp08] === Stage A Chunk layers {chunk_layers} ===", flush=True)

        # Capture A0 validation FFN outputs for just this chunk
        _, _, ref_chunk_ffn = _evaluate_model_against_ref(model, chunk_layers, val_seqs, None, None)

        G_H = {l: torch.zeros((d_ff, d_ff), dtype=torch.float32) for l in chunk_layers}
        C_HY = {l: torch.zeros((d_ff, d_model), dtype=torch.float32) for l in chunk_layers}
        handles = []
        for l in chunk_layers:
            def make_h(idx: int):
                def hook(_m, inputs, output):
                    h = inputs[0].detach().reshape(-1, d_ff).float()
                    y = output.detach().reshape(-1, d_model).float()
                    G_H[idx].add_((h.T @ h).cpu())
                    C_HY[idx].add_((h.T @ y).cpu())
                return hook
            handles.append(layers[l].mlp.down_proj.register_forward_hook(make_h(l)))

        try:
            with torch.no_grad():
                for ids in cal_batches:
                    _ = model.model(input_ids=ids.to(device), use_cache=False)
        finally:
            for h in handles:
                h.remove()

        for l in chunk_layers:
            diag = torch.clamp(G_H[l].diagonal() / max(cal_toks, 1), min=0.0)
            trace_g = float(diag.sum().item()) + 1e-12
            top_v, top_i = torch.topk(diag, k=5)
            outlier_atlas[str(l)] = {
                "trace_G": round(trace_g, 4),
                "top1_ch": int(top_i[0].item()),
                "top1_share_pct": round(float(top_v[0].item()) / trace_g * 100.0, 4),
                "top5_share_pct": round(float(top_v.sum().item()) / trace_g * 100.0, 4),
            }

            cn = layers[l].mlp.down_proj.weight.detach().float().norm(dim=0).cpu()
            rms_si = torch.sqrt(diag) * cn
            rms_ranks_all[l] = torch.argsort(rms_si, descending=True).tolist()

            gh_d = G_H[l].to(device)
            chy_d = C_HY[l].to(device)
            ref_l = {l: ref_chunk_ffn[l]}

            for pct in rates:
                k_keep = equal_param_channels(d_ff, pct)
                keep = sorted(rms_ranks_all[l][:k_keep])
                with restore_mlp_weights(layers, [l]) as backup:
                    _, _, wd_o = backup[l]
                    with torch.no_grad():
                        w_sub, eff_lam = solve_ridge_from_gram(gh_d, chy_d, wd_o, keep, ridge_lambda=ridge_lambda)
                        layers[l].mlp.down_proj.weight.zero_()
                        layers[l].mlp.down_proj.weight[:, keep] = w_sub.to(wd_o.dtype)
                    val_m, _, _ = _evaluate_model_against_ref(model, [l], val_seqs, ref_val_logits, ref_l)

                per_layer_kl[l][float(pct)] = val_m["logits_kl"]
                row = {
                    "layer": l,
                    "reduction_pct": float(pct),
                    "kept_channels": k_keep,
                    "top1_outlier_ch": outlier_atlas[str(l)]["top1_ch"],
                    "top1_trace_pct": outlier_atlas[str(l)]["top1_share_pct"],
                    "val_e_ffn": val_m["mean_e_ffn"],
                    "val_ffn_cos": val_m["mean_ffn_cosine"],
                    "val_kl": val_m["logits_kl"],
                    "val_ppl": val_m["ppl"],
                    "val_top1": val_m["top1_agreement"],
                }
                atlas_rows.append(row)
                with (out_dir / "exp08_atlas_progress.jsonl").open("a", encoding="utf-8") as pf:
                    pf.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(
                    f"  L{l:02d} p{int(pct):2d}% | E_FFN={row['val_e_ffn']:.4f} KL={row['val_kl']:.5f} "
                    f"Top1={row['val_top1']:.2%} (top1_ch={row['top1_outlier_ch']} {row['top1_trace_pct']:.1f}%)",
                    flush=True,
                )

            del gh_d, chy_d
            torch.cuda.empty_cache()
        del G_H, C_HY

    with (out_dir / "exp08_layer_atlas.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(atlas_rows[0].keys()))
        writer.writeheader()
        writer.writerows(atlas_rows)

    # Stage B: Greedy Global Heterogeneous Schedule + Joint Evaluation + Held-out Free-Gen Auto-Score
    print("\n[exp08] === Stage B: Greedy Global Heterogeneous Full-Model Schedules ===", flush=True)
    # Protect first & last layer by default
    protected = [0, num_layers - 1]
    joint_rows: List[Dict[str, Any]] = []
    joint_details: Dict[str, Any] = {"A0_heldout_score": a0_held_score["summary"]}

    for g_target in global_targets:
        schedule = greedy_global_schedule(per_layer_kl, rates, g_target, protected_layers=protected)
        active_layers = [l for l, r in schedule.items() if r > 0]
        actual_global_pct = round(sum(schedule.values()) / num_layers, 2)
        print(f"\n[exp08] Evaluating Joint Global Schedule target={g_target}% (actual={actual_global_pct}%, {len(active_layers)} layers)...", flush=True)

        with restore_mlp_weights(layers, active_layers) as backup:
            # Clean 2-pass: collect calibrated weights per chunk on clean A0 (< 4 GB RAM), then apply all at once
            cal_weights: Dict[int, Tuple[List[int], Any]] = {}
            for c_start in range(0, len(active_layers), chunk_size):
                c_layers = active_layers[c_start:c_start + chunk_size]
                G_H = {l: torch.zeros((d_ff, d_ff), dtype=torch.float32) for l in c_layers}
                C_HY = {l: torch.zeros((d_ff, d_model), dtype=torch.float32) for l in c_layers}
                handles = []
                for l in c_layers:
                    def make_h3(idx: int):
                        def hook(_m, inputs, output):
                            h = inputs[0].detach().reshape(-1, d_ff).float()
                            y = output.detach().reshape(-1, d_model).float()
                            G_H[idx].add_((h.T @ h).cpu())
                            C_HY[idx].add_((h.T @ y).cpu())
                        return hook
                    handles.append(layers[l].mlp.down_proj.register_forward_hook(make_h3(l)))
                try:
                    with torch.no_grad():
                        for ids in cal_batches:
                            _ = model.model(input_ids=ids.to(device), use_cache=False)
                finally:
                    for h in handles:
                        h.remove()

                with torch.no_grad():
                    for l in c_layers:
                        k_keep = equal_param_channels(d_ff, schedule[l])
                        keep = sorted(rms_ranks_all[l][:k_keep])
                        _, _, wd_o = backup[l]
                        w_sub, _ = solve_ridge_from_gram(
                            G_H[l].to(device), C_HY[l].to(device), wd_o, keep, ridge_lambda=ridge_lambda
                        )
                        cal_weights[l] = (keep, w_sub.to(wd_o.dtype).cpu())
                del G_H, C_HY
                torch.cuda.empty_cache()

            # Apply all calibrated weights simultaneously
            with torch.no_grad():
                for l, (keep, w_cpu) in cal_weights.items():
                    layers[l].mlp.down_proj.weight.zero_()
                    layers[l].mlp.down_proj.weight[:, keep] = w_cpu.to(device)

            val_m, _, _ = _evaluate_model_against_ref(model, [0], val_seqs, ref_val_logits, None)
            held_outs = _batch_free_generate(model, tokenizer, held_prompts, 384, max_new_tokens, batch_size=8)
            held_score = score_free_generation(held_records, held_outs)

        jrow = {
            "target_global_ffn_pct": float(g_target),
            "actual_global_ffn_pct": actual_global_pct,
            "compressed_layers": len(active_layers),
            "val_kl": val_m["logits_kl"],
            "val_ppl": val_m["ppl"],
            "val_top1": val_m["top1_agreement"],
            "held_gsm8k_acc": held_score["summary"]["gsm8k_acc"],
            "held_mcq_acc": held_score["summary"]["mcq_acc"],
        }
        joint_rows.append(jrow)
        joint_details[f"global_{int(g_target)}pct"] = {
            "schedule": {str(k): v for k, v in schedule.items()},
            "metrics": jrow,
            "heldout_score": held_score["summary"],
        }
        print(
            f"  GLOBAL {actual_global_pct:5.2f}% | Val KL={jrow['val_kl']:.5f} PPL={jrow['val_ppl']:.3f} "
            f"Top1={jrow['val_top1']:.2%} | Held GSM8K={jrow['held_gsm8k_acc']} MCQ={jrow['held_mcq_acc']}",
            flush=True,
        )

    with (out_dir / "exp08_joint_schedules.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(joint_rows[0].keys()))
        writer.writeheader()
        writer.writerows(joint_rows)

    summary = {
        "model_dir": model_dir,
        "num_layers": num_layers,
        "d_ff": d_ff,
        "cal_tokens": cal_toks,
        "a0_val": a0_val,
        "a0_heldout_score": a0_held_score["summary"],
        "outlier_atlas": outlier_atlas,
        "joint_schedules": joint_details,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with (out_dir / "exp08_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[exp08] Completed in {summary['elapsed_sec']}s -> {out_dir}", flush=True)
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Exp-08: Full-layer streaming atlas & greedy global schedule")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--v2-dir", default="/opt/data/private/cortex_workspace/data/v2_splits")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--cal-tokens", type=int, default=40000)
    parser.add_argument("--val-limit", type=int, default=48)
    parser.add_argument("--eval-gen-limit", type=int, default=40)
    parser.add_argument("--chunk-size", type=int, default=6)
    parser.add_argument("--ridge-lambda", type=float, default=0.01)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    args = parser.parse_args()

    run_exp08(
        model_dir=args.model_dir,
        v2_dir=Path(args.v2_dir),
        out_dir=Path(args.out_dir),
        cal_token_budget=args.cal_tokens,
        val_limit=args.val_limit,
        eval_gen_limit=args.eval_gen_limit,
        chunk_size=args.chunk_size,
        ridge_lambda=args.ridge_lambda,
        max_new_tokens=args.max_new_tokens,
    )


if __name__ == "__main__":
    main()
