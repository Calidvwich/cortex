"""Exp-09A: Sequential Error-Compensating Ridge + Physical Heterogeneous FFN Export.

Builds directly on Exp-08's 36-layer atlas (`exp08_summary.json`) without re-scanning
single layers:
  - Stage A (Head-to-Head Zero-Training Calibration):
      Compares Exp-08's independent A0 calibration (`indep_a0`, loaded from summary)
      against two streaming O(1)-RAM sequential error-compensating Ridge solvers:
        1) `seq_ffn`:   uses compressed-model inputs H_l^{comp} to match clean Y_l^{A0}
        2) `seq_block`: uses H_l^{comp} to match clean block output X_{l+1}^{A0} - X_l^{post_attn,comp}
      Evaluates V2 Validation (KL / PPL / Top-1) + 60-question Held-out Free-Gen
      auto-scoring (GSM8K + MMLU/C-Eval MCQ) at 20%, 30%, 40% global FFN cuts.
  - Stage B (Physical Heterogeneous Slice Export & Reload Verification):
      Physically slices `gate_proj / up_proj / down_proj` to per-layer widths k_l,
      saves compact safetensors + `cortex_hetero_ffn.json`, reloads from disk on a
      clean instance, verifies exact logit equivalence against the masked model, and
      benchmarks real disk size, GPU VRAM, and decode throughput (tok/s) vs A0.
"""

from __future__ import annotations

import argparse
import copy
import csv
import gc
import inspect
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.analysis.exp06_midlayer import _format_prompts, equal_param_channels, restore_mlp_weights
from src.analysis.exp07_fullrank import _load_jsonl_prompts, solve_ridge_from_gram
from src.analysis.exp08_full_atlas import _batch_free_generate, _load_jsonl_records, score_free_generation
from src.compression.hetero_export import apply_hetero_ffn_slice, load_hetero_qwen2, save_hetero_qwen2


def _call_decoder_layer(model: Any, layer: Any, hidden_states: Any, supports_pos_emb: bool) -> Any:
    """Invoke a single Qwen2DecoderLayer identically to Qwen2Model.forward for unpadded seqs."""
    import torch

    seq_len = hidden_states.shape[1]
    position_ids = torch.arange(seq_len, device=hidden_states.device, dtype=torch.long).unsqueeze(0)
    kwargs: Dict[str, Any] = {"position_ids": position_ids, "use_cache": False}
    if supports_pos_emb and hasattr(model.model, "rotary_emb"):
        kwargs["position_embeddings"] = model.model.rotary_emb(hidden_states, position_ids)
    out = layer(hidden_states, **kwargs)
    return out[0] if isinstance(out, tuple) else out


def compute_clean_rms_ranks(
    model: Any,
    cal_batches: Sequence[Any],
    *,
    chunk_size: int = 6,
) -> Dict[int, List[int]]:
    """Compute clean A0 scale-invariant RMS channel rankings for all layers in O(1) RAM."""
    import torch

    layers = model.model.layers
    num_layers = len(layers)
    d_ff = int(model.config.intermediate_size)
    device = next(model.parameters()).device
    rms_ranks: Dict[int, List[int]] = {}
    total_toks = sum(int(ids.shape[1]) for ids in cal_batches)

    for c_start in range(0, num_layers, chunk_size):
        c_layers = list(range(c_start, min(c_start + chunk_size, num_layers)))
        sq_sum = {l: torch.zeros(d_ff, dtype=torch.float64) for l in c_layers}
        handles = []
        for l in c_layers:
            def make_h(idx: int):
                def hook(_m, inputs, _output):
                    h = inputs[0].detach().reshape(-1, d_ff).float()
                    sq_sum[idx].add_((h * h).sum(dim=0).double().cpu())
                return hook
            handles.append(layers[l].mlp.down_proj.register_forward_hook(make_h(l)))
        try:
            with torch.no_grad():
                for ids in cal_batches:
                    _ = model.model(input_ids=ids.to(device), use_cache=False)
        finally:
            for h in handles:
                h.remove()

        for l in c_layers:
            diag = (sq_sum[l] / max(total_toks, 1)).float().clamp(min=0.0)
            cn = layers[l].mlp.down_proj.weight.detach().float().norm(dim=0).cpu()
            rms_si = torch.sqrt(diag) * cn
            rms_ranks[l] = torch.argsort(rms_si, descending=True).tolist()
        del sq_sum
    return rms_ranks


def sequential_calibrate_schedule(
    model: Any,
    cal_batches: Sequence[Any],
    schedule: Dict[int, float],
    rms_ranks_all: Dict[int, List[int]],
    *,
    mode: str = "seq_ffn",
    ridge_lambda: float = 0.1,
) -> Dict[int, Tuple[List[int], Any]]:
    """Layer-by-layer streaming sequential error-compensating Ridge calibration.

    Note: Mutates active layers' `down_proj.weight` in place (caller should wrap in
    `restore_mlp_weights`). Returns `{layer_idx: (keep_indices, w_sub_cpu)}`.

    Modes:
      - `seq_ffn`:   match clean A0 FFN output Y_l^{A0} using compressed-model H_l^{comp}
      - `seq_block`: match clean A0 block output X_{l+1}^{A0} - X_l^{post_attn,comp}
                     (actively cancels upstream residual drift)
    """
    import torch

    if mode not in ("seq_ffn", "seq_block"):
        raise ValueError(f"Unsupported sequential calibration mode: {mode}")

    layers = model.model.layers
    d_ff = int(model.config.intermediate_size)
    d_model = int(model.config.hidden_size)
    device = next(model.parameters()).device

    active_layers = sorted(l for l, pct in schedule.items() if float(pct) > 0.0)
    if not active_layers:
        return {}
    last_active = max(active_layers)
    first_active = min(active_layers)

    supports_pos_emb = "position_embeddings" in inspect.signature(layers[0].forward).parameters

    # Buffer only ONE layer's hidden states across calibration set (~164 MiB FP16 at 40k tokens)
    with torch.no_grad():
        x_clean = [model.model.embed_tokens(ids.to(device)).cpu() for ids in cal_batches]
    x_comp = [x.clone() for x in x_clean]

    calibrated: Dict[int, Tuple[List[int], Any]] = {}

    for l in range(last_active + 1):
        layer = layers[l]
        if l not in active_layers:
            with torch.no_grad():
                for b in range(len(x_clean)):
                    xc_out = _call_decoder_layer(model, layer, x_clean[b].to(device), supports_pos_emb).cpu()
                    x_clean[b] = xc_out
                    if l > first_active:
                        x_comp[b] = _call_decoder_layer(model, layer, x_comp[b].to(device), supports_pos_emb).cpu()
                    else:
                        x_comp[b] = xc_out.clone()
            continue

        # Active compressed layer: accumulate streaming Gram (H_comp^T H_comp, H_comp^T Y_target)
        G_H = torch.zeros((d_ff, d_ff), dtype=torch.float32, device=device)
        C_HY = torch.zeros((d_ff, d_model), dtype=torch.float32, device=device)
        captured: Dict[str, Any] = {}

        def down_hook(_m, inputs, output):
            captured["h"] = inputs[0].detach()
            captured["y"] = output.detach()

        handle = layer.mlp.down_proj.register_forward_hook(down_hook)
        try:
            with torch.no_grad():
                for b in range(len(x_clean)):
                    # 1) Clean A0 pass through layer l
                    xc_in = x_clean[b].to(device)
                    xc_out = _call_decoder_layer(model, layer, xc_in, supports_pos_emb)
                    y_clean = captured["y"].reshape(-1, d_model).float()

                    # 2) Compressed-state pass through clean layer l (to collect H_comp & post_attn_comp)
                    xp_in = x_comp[b].to(device)
                    xp_out_clean_mlp = _call_decoder_layer(model, layer, xp_in, supports_pos_emb)
                    h_comp = captured["h"].reshape(-1, d_ff).float()
                    y_comp_clean_mlp = captured["y"].reshape(-1, d_model).float()

                    if mode == "seq_ffn":
                        y_target = y_clean
                    else:
                        # X_{l+1}^{comp_clean} = X_l^{post_attn,comp} + y_comp_clean_mlp
                        # => X_l^{post_attn,comp} = xp_out_clean_mlp - y_comp_clean_mlp
                        post_attn_comp = xp_out_clean_mlp.reshape(-1, d_model).float() - y_comp_clean_mlp
                        y_target = xc_out.reshape(-1, d_model).float() - post_attn_comp

                    G_H.add_(h_comp.T @ h_comp)
                    C_HY.add_(h_comp.T @ y_target)
                    x_clean[b] = xc_out.cpu()
        finally:
            handle.remove()

        k_keep = equal_param_channels(d_ff, float(schedule[l]))
        keep = sorted(rms_ranks_all[l][:k_keep])
        wd_orig = layer.mlp.down_proj.weight.detach()
        with torch.no_grad():
            w_sub, _eff_lam = solve_ridge_from_gram(G_H, C_HY, wd_orig, keep, ridge_lambda=ridge_lambda)
            w_sub_cast = w_sub.to(wd_orig.dtype)
            layer.mlp.down_proj.weight.zero_()
            layer.mlp.down_proj.weight[:, keep] = w_sub_cast
            calibrated[l] = (keep, w_sub_cast.cpu())

        del G_H, C_HY
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Advance x_comp through the newly compressed layer l
        if l < last_active:
            with torch.no_grad():
                for b in range(len(x_comp)):
                    x_comp[b] = _call_decoder_layer(model, layer, x_comp[b].to(device), supports_pos_emb).cpu()

    return calibrated


def _benchmark_decode(
    model: Any,
    tokenizer: Any,
    prompt_text: str,
    *,
    gen_tokens: int = 128,
    warmup: int = 1,
    runs: int = 3,
) -> Dict[str, Any]:
    """Measure real GPU VRAM and steady-state decode throughput (tok/s)."""
    import torch

    device = next(model.parameters()).device
    inputs = tokenizer(prompt_text, return_tensors="pt").to(device)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    with torch.no_grad():
        for _ in range(warmup):
            _ = model.generate(
                **inputs,
                max_new_tokens=32,
                min_new_tokens=32,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        times = []
        actual_new = 0
        for _ in range(runs):
            t0 = time.perf_counter()
            out = model.generate(
                **inputs,
                max_new_tokens=gen_tokens,
                min_new_tokens=gen_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
            actual_new = int(out.shape[1] - inputs["input_ids"].shape[1])

    avg_sec = sum(times) / len(times)
    mem_alloc = torch.cuda.memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0
    mem_peak = torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0
    return {
        "new_tokens": actual_new,
        "avg_sec": round(avg_sec, 4),
        "tokens_per_sec": round(actual_new / max(avg_sec, 1e-6), 2),
        "gpu_alloc_mib": round(mem_alloc, 2),
        "gpu_peak_mib": round(mem_peak, 2),
    }


def _eval_val_logits(
    model: Any,
    val_seqs: Sequence[Any],
    ref_val_logits: Sequence[Any],
) -> Dict[str, float]:
    """Compute validation KL, PPL, and Top-1 agreement against cached A0 logits."""
    import torch
    import torch.nn.functional as F

    device = next(model.parameters()).device
    kl_sum = 0.0
    nll_sum = 0.0
    top1_ok = 0
    total_tok = 0

    with torch.no_grad():
        for ids, ref_log in zip(val_seqs, ref_val_logits):
            ids_d = ids.to(device)
            logits = model(input_ids=ids_d, use_cache=False).logits[0, :-1].float()
            ref_d = ref_log.to(device).float()
            targets = ids_d[0, 1:]

            p_ref = F.softmax(ref_d, dim=-1)
            log_p_ref = F.log_softmax(ref_d, dim=-1)
            log_p_cur = F.log_softmax(logits, dim=-1)

            kl_sum += float((p_ref * (log_p_ref - log_p_cur)).sum().item())
            nll_sum += float(F.cross_entropy(logits, targets, reduction="sum").item())
            top1_ok += int((logits.argmax(dim=-1) == ref_d.argmax(dim=-1)).sum().item())
            total_tok += int(targets.numel())

    return {
        "val_kl": round(kl_sum / max(total_tok, 1), 6),
        "val_ppl": round(float(torch.exp(torch.tensor(nll_sum / max(total_tok, 1))).item()), 4),
        "val_top1": round(top1_ok / max(total_tok, 1), 6),
    }


def run_exp09(
    *,
    model_dir: str,
    exp08_summary_path: Path,
    v2_dir: Path,
    out_dir: Path,
    targets: Sequence[int] = (20, 30, 40),
    export_targets: Sequence[int] = (20, 30),
    cal_token_budget: int = 40000,
    val_limit: int = 48,
    eval_gen_limit: int = 60,
    ridge_lambda: float = 0.1,
    max_new_tokens: int = 384,
) -> Path:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)

    with exp08_summary_path.open("r", encoding="utf-8") as f:
        exp08_sum = json.load(f)

    print("[exp09] Loaded Exp-08 schedules from:", exp08_summary_path, flush=True)
    for k, v in exp08_sum.get("joint_schedules", {}).items():
        if k.startswith("global_"):
            active = {int(lk): rv for lk, rv in v["schedule"].items() if float(rv) > 0}
            print(f"  Exp-08 {k}: {len(active)} active layers -> {active}", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    print(f"[exp09] Loading model from {model_dir}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=dtype, trust_remote_code=False)
    model.to(device)
    model.eval()

    # Load V2 splits
    cal_raw = _load_jsonl_prompts(v2_dir / "calibration.jsonl")
    val_raw = _load_jsonl_prompts(v2_dir / "validation.jsonl", limit=val_limit)
    held_records = _load_jsonl_records(v2_dir / "heldout.jsonl", limit=eval_gen_limit)

    cal_prompts = _format_prompts(tokenizer, cal_raw, use_chat_template=True)
    val_prompts = _format_prompts(tokenizer, val_raw, use_chat_template=True)
    held_prompts = _format_prompts(tokenizer, [r["prompt"] for r in held_records], use_chat_template=True)

    cal_batches = []
    cal_toks = 0
    for p in cal_prompts:
        ids = tokenizer(p, return_tensors="pt", truncation=True, max_length=256)["input_ids"]
        cal_batches.append(ids)
        cal_toks += int(ids.shape[1])
        if cal_toks >= cal_token_budget:
            break
    print(f"[exp09] Calibration set: {len(cal_batches)} prompts, {cal_toks} tokens", flush=True)

    # A0 Validation reference logits + A0 benchmark
    val_seqs = []
    ref_val_logits = []
    with torch.no_grad():
        for p in val_prompts:
            ids = tokenizer(p, return_tensors="pt", truncation=True, max_length=256)["input_ids"]
            val_seqs.append(ids)
            logits = model(input_ids=ids.to(device), use_cache=False).logits[0, :-1].half().cpu()
            ref_val_logits.append(logits)

    a0_val = _eval_val_logits(model, val_seqs, ref_val_logits)
    a0_bench = _benchmark_decode(model, tokenizer, val_prompts[0], gen_tokens=128)
    print(f"[exp09] A0 Val PPL={a0_val['val_ppl']} | Bench={a0_bench}", flush=True)

    # Clean A0 SI-RMS ranks (exact same channel selection as Exp-08)
    print("[exp09] Computing clean A0 SI-RMS channel rankings...", flush=True)
    rms_ranks_all = compute_clean_rms_ranks(model, cal_batches, chunk_size=6)

    # Stage A: Compare Exp-08 indep_a0 vs seq_ffn vs seq_block
    comparison_rows: List[Dict[str, Any]] = []
    best_calibrated_by_target: Dict[int, Dict[str, Any]] = {}

    for tgt in targets:
        key = f"global_{int(tgt)}pct"
        if key not in exp08_sum.get("joint_schedules", {}):
            print(f"[exp09] Skipping {key}: not in Exp-08 summary", flush=True)
            continue
        sched_str = exp08_sum["joint_schedules"][key]["schedule"]
        schedule = {int(k): float(v) for k, v in sched_str.items()}
        active_layers = sorted(l for l, r in schedule.items() if r > 0)
        exp08_m = exp08_sum["joint_schedules"][key]["metrics"]

        comparison_rows.append({
            "target_pct": float(tgt),
            "actual_pct": exp08_m["actual_global_ffn_pct"],
            "method": "indep_a0_exp08",
            "compressed_layers": len(active_layers),
            "val_kl": exp08_m["val_kl"],
            "val_ppl": exp08_m["val_ppl"],
            "val_top1": exp08_m["val_top1"],
            "held_gsm8k_acc": exp08_m["held_gsm8k_acc"],
            "held_mcq_acc": exp08_m["held_mcq_acc"],
            "cal_sec": 0.0,
        })

        best_kl_for_tgt = float("inf")
        for mode in ("seq_ffn", "seq_block"):
            print(f"\n[exp09] === Target {tgt}% ({len(active_layers)} layers) | mode={mode} ===", flush=True)
            with restore_mlp_weights(model.model.layers, active_layers):
                tc0 = time.time()
                cal_weights = sequential_calibrate_schedule(
                    model, cal_batches, schedule, rms_ranks_all, mode=mode, ridge_lambda=ridge_lambda
                )
                cal_sec = round(time.time() - tc0, 2)

                val_m = _eval_val_logits(model, val_seqs, ref_val_logits)
                held_outs = _batch_free_generate(model, tokenizer, held_prompts, 384, max_new_tokens, batch_size=8)
                held_score = score_free_generation(held_records, held_outs)

                # Capture first 3 val logits for exact physical-export equivalence verification
                masked_probe_logits = []
                if int(tgt) in export_targets:
                    with torch.no_grad():
                        for ids in val_seqs[:3]:
                            masked_probe_logits.append(
                                model(input_ids=ids.to(device), use_cache=False).logits.float().cpu()
                            )

            row = {
                "target_pct": float(tgt),
                "actual_pct": exp08_m["actual_global_ffn_pct"],
                "method": mode,
                "compressed_layers": len(active_layers),
                "val_kl": val_m["val_kl"],
                "val_ppl": val_m["val_ppl"],
                "val_top1": val_m["val_top1"],
                "held_gsm8k_acc": held_score["summary"]["gsm8k_acc"],
                "held_mcq_acc": held_score["summary"]["mcq_acc"],
                "cal_sec": cal_sec,
            }
            comparison_rows.append(row)
            print(
                f"  [{mode}] cal={cal_sec}s | Val KL={row['val_kl']:.5f} (Exp08={exp08_m['val_kl']:.5f}) "
                f"PPL={row['val_ppl']:.3f} Top1={row['val_top1']:.2%} | "
                f"Held GSM8K={row['held_gsm8k_acc']} MCQ={row['held_mcq_acc']}",
                flush=True,
            )

            if int(tgt) in export_targets and val_m["val_kl"] < best_kl_for_tgt:
                best_kl_for_tgt = val_m["val_kl"]
                best_calibrated_by_target[int(tgt)] = {
                    "mode": mode,
                    "schedule": schedule,
                    "cal_weights": cal_weights,
                    "masked_probe_logits": masked_probe_logits,
                    "metrics": row,
                }

    with (out_dir / "exp09_seq_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(comparison_rows[0].keys()))
        writer.writeheader()
        writer.writerows(comparison_rows)

    # Free base model before physical export + reload benchmarks to measure clean GPU VRAM
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Stage B: Physical Heterogeneous Slice Export, Reload Equivalence & GPU Benchmark
    export_reports: List[Dict[str, Any]] = []
    for tgt in sorted(best_calibrated_by_target.keys()):
        info = best_calibrated_by_target[tgt]
        export_dir = out_dir / f"exported_{tgt}pct_{info['mode']}"
        print(f"\n[exp09] === Stage B: Physical Export {tgt}% ({info['mode']}) -> {export_dir} ===", flush=True)

        m_src = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=dtype, trust_remote_code=False)
        keep_map = {l: keep for l, (keep, _w) in info["cal_weights"].items()}
        down_map = {l: w for l, (_keep, w) in info["cal_weights"].items()}

        slice_stats = apply_hetero_ffn_slice(m_src, keep_map, calibrated_down_by_layer=down_map)
        manifest = save_hetero_qwen2(
            m_src,
            tokenizer,
            export_dir,
            per_layer_intermediate_size=slice_stats["per_layer_intermediate_size"],
            schedule={str(k): v for k, v in info["schedule"].items()},
            keep_indices_by_layer=keep_map,
            extra_meta={"mode": info["mode"], "target_pct": tgt, "metrics": info["metrics"]},
        )
        del m_src
        gc.collect()

        # Reload from disk into clean GPU instance and verify exact logit equivalence
        m_reloaded = load_hetero_qwen2(export_dir, device=device, torch_dtype=dtype)
        max_diff = 0.0
        with torch.no_grad():
            for ids, ref_l in zip(val_seqs[:3], info["masked_probe_logits"]):
                cur_l = m_reloaded(input_ids=ids.to(device), use_cache=False).logits.float().cpu()
                diff = float((cur_l - ref_l).abs().max().item())
                if diff > max_diff:
                    max_diff = diff

        reloaded_bench = _benchmark_decode(m_reloaded, tokenizer, val_prompts[0], gen_tokens=128)
        del m_reloaded
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        rep = {
            "target_pct": tgt,
            "winning_mode": info["mode"],
            "export_dir": str(export_dir),
            "ffn_reduction_pct": slice_stats["ffn_reduction_pct"],
            "saved_bf16_mib": slice_stats["saved_bf16_mib"],
            "weights_disk_mib": manifest["weights_disk_mib"],
            "reload_max_abs_logit_diff": round(max_diff, 6),
            "a0_gpu_alloc_mib": a0_bench["gpu_alloc_mib"],
            "exported_gpu_alloc_mib": reloaded_bench["gpu_alloc_mib"],
            "gpu_vram_saved_mib": round(a0_bench["gpu_alloc_mib"] - reloaded_bench["gpu_alloc_mib"], 2),
            "a0_tok_per_sec": a0_bench["tokens_per_sec"],
            "exported_tok_per_sec": reloaded_bench["tokens_per_sec"],
        }
        export_reports.append(rep)
        print(
            f"  [EXPORT {tgt}%] disk={rep['weights_disk_mib']} MiB | "
            f"VRAM={rep['exported_gpu_alloc_mib']} MiB (saved {rep['gpu_vram_saved_mib']} MiB) | "
            f"max_logit_diff={rep['reload_max_abs_logit_diff']} | "
            f"tok/s={rep['exported_tok_per_sec']} (A0={rep['a0_tok_per_sec']})",
            flush=True,
        )

    summary = {
        "model_dir": model_dir,
        "exp08_summary": str(exp08_summary_path),
        "cal_tokens": cal_toks,
        "ridge_lambda": ridge_lambda,
        "a0_val": a0_val,
        "a0_heldout_score": exp08_sum.get("a0_heldout_score"),
        "a0_bench": a0_bench,
        "comparison": comparison_rows,
        "exports": export_reports,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with (out_dir / "exp09_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n[exp09] Completed in {summary['elapsed_sec']}s -> {out_dir}", flush=True)
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Exp-09A: Sequential Ridge + Physical Hetero FFN Export")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--exp08-summary", required=True)
    parser.add_argument("--v2-dir", default="/opt/data/private/cortex_workspace/data/v2_splits")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--targets", default="20,30,40")
    parser.add_argument("--export-targets", default="20,30")
    parser.add_argument("--cal-tokens", type=int, default=40000)
    parser.add_argument("--val-limit", type=int, default=48)
    parser.add_argument("--eval-gen-limit", type=int, default=60)
    parser.add_argument("--ridge-lambda", type=float, default=0.1)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    args = parser.parse_args()

    targets = [int(x.strip()) for x in args.targets.split(",") if x.strip()]
    export_targets = [int(x.strip()) for x in args.export_targets.split(",") if x.strip()]

    run_exp09(
        model_dir=args.model_dir,
        exp08_summary_path=Path(args.exp08_summary),
        v2_dir=Path(args.v2_dir),
        out_dir=Path(args.out_dir),
        targets=targets,
        export_targets=export_targets,
        cal_token_budget=args.cal_tokens,
        val_limit=args.val_limit,
        eval_gen_limit=args.eval_gen_limit,
        ridge_lambda=args.ridge_lambda,
        max_new_tokens=args.max_new_tokens,
    )


if __name__ == "__main__":
    main()
