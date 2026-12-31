"""Exp-05. Paired random controls and width sweeps on a single device."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import statistics
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

from src.analysis.redundancy_probe import effective_energy_counts, load_domain_probes


def allocate(k99, width, removal_pct, policy):
    """Allocate exactly the same total under either policy, including rounding."""
    if policy not in ("k99", "equal") or not 0 <= removal_pct < 100:
        raise ValueError("Invalid allocation or removal percentage")
    weights = {i: max(1, k) if policy == "k99" else 1 for i, k in k99.items()}
    target = round(len(weights) * width * (1 - removal_pct / 100))
    if target < len(weights):
        raise ValueError("Budget cannot keep one channel per layer")
    kept = {}
    while weights:
        remaining = target - sum(kept.values())
        total = sum(weights.values())
        quota = {i: remaining * w / total for i, w in weights.items()}
        # Saturated layers release their excess to the other layers.
        capped = [i for i, q in quota.items() if q >= width]
        if capped:
            for i in capped:
                kept[i] = width
                del weights[i]
            continue
        small = [i for i, q in quota.items() if q < 1]
        if small:
            for i in small:
                kept[i] = 1
                del weights[i]
            continue
        kept.update({i: int(q) for i, q in quota.items()})
        order = sorted(weights, key=lambda i: (-(quota[i] - kept[i]), i))
        for i in order[:target - sum(kept.values())]:
            kept[i] += 1
        break
    return dict(sorted(kept.items()))


def cases(exp, part):
    """Each case specifies part, removal %, allocation, group and random seed."""
    anchor, seeds = exp["anchor_pct"], exp["seeds"]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Seeds must be nonempty and distinct")
    yield "reference", 0, "full", "A0", None
    if part in ("all", "fixed"):
        for group in ("A6", "A7", "A8", "A10"):
            yield "fixed", anchor, "k99", group, None
        for seed in seeds:
            for group in ("A1", "A9"):
                yield "fixed", anchor, "k99", group, seed
    if part in ("all", "scan"):
        for pct in exp["scan_pct"]:
            for policy in ("k99", "equal"):
                yield "scan", pct, policy, "A4", None
                yield "scan", pct, policy, "A6", None
                for seed in seeds:
                    yield "scan", pct, policy, "A9", seed


def probes(data):
    splits = {}
    for name in ("calibration", "regression"):
        domains = load_domain_probes(Path(data[name + "_path"]))
        rows = [(domain, text) for domain, items in domains.items() for text in items]
        if not rows or any(not p.strip() for _, p in rows):
            raise ValueError(f"Empty prompt or split: {name}")
        splits[name] = rows
    for field in (0, 1):
        left, right = ([row[field].strip() for row in rows] for rows in splits.values())
        if set(left).intersection(right):
            raise ValueError("Calibration and regression overlap in domains or prompts")
    return splits


@contextmanager
def capture_inputs(modules):
    """Capture the exact signed post-SwiGLU activations, in sequence order."""
    handles, activations = [], {i: [] for i in modules}
    try:
        for i, module in modules.items():
            def hook(_m, args, index=i):
                h = args[0].detach()
                activations[index].append(h.reshape(-1, h.shape[-1]).cpu())
            handles.append(module.register_forward_pre_hook(hook))
        yield activations
    finally:
        for handle in handles:
            handle.remove()


def rankings(activation, original, exp):
    import numpy as np
    import torch

    width = next(iter(original.values())).shape[1]
    ranks = {"raw": {}, "mean": {}, "rms": {}}
    k99, peak = {}, {}
    for i, h in activation.items():
        # Match Exp-04: token-weighted sums, FP32 within each sequence.
        norm = original[i].float().norm(dim=0)
        sums = torch.zeros(3, width, dtype=torch.float64)
        maximum = torch.zeros(width)
        for chunk in h:
            a = chunk.to(norm.device).float().abs()
            c = a * norm
            sums += torch.stack((a.sum(0), c.sum(0), c.square().sum(0))).double().cpu()
            maximum = torch.maximum(maximum, c.amax(0).cpu())
        raw, mean, ms = (sums / sum(len(x) for x in h)).numpy()
        k99[i] = effective_energy_counts(mean, [0.99])["k99"]
        if not k99[i]:
            raise ValueError(f"Zero contribution in layer {i}")
        for method, score in (("raw", raw), ("mean", mean), ("rms", np.sqrt(ms))):
            ranks[method][i] = np.argsort(score)[::-1].tolist()
        count = max(1, round(width * exp["max_protect_fraction"]))
        peak[i] = set(np.argsort(maximum.numpy())[::-1][:count].tolist())

    # Shared permutation prefixes pair A1/A9 and keep masks nested across budgets.
    for seed in exp["seeds"]:
        rng = np.random.default_rng(seed)
        ranks[seed] = {i: rng.permutation(width).tolist() for i in original}
    return ranks, k99, peak


def mask_for(group, seed, ranks, budget):
    key = {"A1": seed, "A9": seed, "A7": "raw", "A8": "mean"}.get(group, "rms")
    return {i: sorted(ranks[key][i][:k]) for i, k in budget.items()}


def fresh_inputs(model, module, seqs, device):
    import torch

    with capture_inputs({0: module}) as captured:
        for seq in seqs:
            model.model(input_ids=seq.to(device), use_cache=False)
    return torch.cat(captured[0])


@contextmanager
def intervention(model, modules, original, group, indices, inputs, targets, cal_seqs, ridge_lambda):
    """Restore the full reference weights even if evaluation or a solve fails."""
    import torch
    from src.analysis.shallow_ablation_eval import solve_ridge_down_proj

    lambdas = {}
    try:
        for i in sorted(modules):
            w, keep = original[i], indices[i]
            selected = w[:, keep]
            if group not in ("A1", "A4"):
                # A10 uses the already updated prefix, but frozen A0 targets,
                # A0 weight prior, masks and calibration sequences throughout.
                h = inputs[i]
                if group == "A10" and i != min(modules):
                    h = fresh_inputs(model, modules[i], cal_seqs, w.device)
                selected, lambdas[i] = solve_ridge_down_proj(
                    h[:, keep].to(w.device), targets[i].to(w.device), selected,
                    ridge_lambda=ridge_lambda, return_lambda=True,
                )
            weight = modules[i].weight
            weight.zero_()
            weight[:, keep] = selected.to(weight.dtype)
        yield lambdas
    finally:
        for i, module in modules.items():
            module.weight.copy_(original[i])


def independent(model, tokenizer, rows, data):
    """Greedy free decoding on regression prompts. No A0 continuation as input."""
    device = next(model.parameters()).device
    size = data["generation_batch_size"]
    outputs = []
    for start in range(0, len(rows), size):
        batch = rows[start:start + size]
        encoded = tokenizer([p for _, p in batch], padding=True, truncation=True,
                            max_length=data["max_prompt_len"], return_tensors="pt")
        ids, attention = encoded["input_ids"].to(device), encoded["attention_mask"].to(device)
        tokens = model.generate(input_ids=ids, attention_mask=attention, do_sample=False,
                                max_new_tokens=data["independent_new_tokens"],
                                pad_token_id=tokenizer.pad_token_id)
        answers = tokenizer.batch_decode(tokens[:, ids.shape[1]:], skip_special_tokens=True)
        for (domain, prompt), answer in zip(batch, answers):
            outputs.append({"domain": domain, "prompt": prompt, "output": answer})
    return outputs

METRICS = ("mean_e_ffn", "mean_ffn_cosine", "logits_kl", "ppl", "top1_agreement")


def export_tables(out, rows):
    """Summarize only within a given part, allocation, budget and method."""
    grouped = defaultdict(list)
    for row in rows:
        key = (row["part"], row["requested_pct"], row["policy"], row["group"])
        grouped[key].append(row)
    aggregate = []
    for (part, pct, policy, group), items in grouped.items():
        result = dict(part=part, requested_pct=pct, policy=policy, group=group, n=len(items))
        for metric in METRICS:
            values = [row[metric] for row in items]
            worst = min if metric in ("mean_ffn_cosine", "top1_agreement") else max
            result[metric + "_mean"] = statistics.mean(values)
            result[metric + "_sd"] = statistics.stdev(values) if len(values) > 1 else None
            result[metric + "_worst"] = worst(values)
        aggregate.append(result)
    for name, records in (("comparison", rows), ("aggregate", aggregate)):
        with (out / f"exp05_{name}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def evaluate(model, tokenizer, config, part, out):
    import torch
    from src.analysis.shallow_ablation_eval import _build_eval_sequences, _evaluate_model_against_ref

    start = time.monotonic()
    data, exp = config["data"], config["experiment"]
    plan = list(cases(exp, part))
    layers = model.model.layers
    ids = exp["layers"]
    if not ids or ids != sorted(set(ids)) or ids[0] < 0 or ids[-1] >= len(layers):
        raise ValueError("Expected distinct increasing target layer indices")
    modules = {i: layers[i].mlp.down_proj for i in ids}
    original = {i: m.weight.detach().clone() for i, m in modules.items()}
    width = original[ids[0]].shape[1]
    if any(layer.mlp.down_proj.in_features != width for layer in layers):
        raise ValueError("Expected a uniform original FFN width")
    splits = probes(data)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    print("Building A0 sequences and calibration statistics...", flush=True)
    seqs, refs, baseline = {}, {}, {}
    for split, entries in splits.items():
        seqs[split] = _build_eval_sequences(
            model, tokenizer, [p for _, p in entries], data["max_prompt_len"], data["reference_new_tokens"]
        )
        # Regression sequences never contribute to the ranking or ridge fit.
        with capture_inputs(modules if split == "calibration" else {}) as captured:
            metrics, logits, ffn = _evaluate_model_against_ref(model, ids, seqs[split], None, None)
        if split == "calibration":
            calibration_inputs = captured
        refs[split] = (logits, ffn)
        baseline[split] = metrics

    ranks, k99, peak = rankings(calibration_inputs, original, exp)
    inputs = {i: torch.cat(calibration_inputs[i]) for i in ids}
    targets = {i: torch.cat(refs["calibration"][1][i]) for i in ids}
    report = {
        "run_name": out.name, "config": config, "part": part, "k99_budgets": k99,
        "k99_extra_max_channels": {
            i: len(peak[i].difference(ranks["rms"][i][:k99[i]])) for i in ids
        },
        "split_sizes": {s: len(items) for s, items in splits.items()},
        "split_sha256": {s: hashlib.sha256(json.dumps(items).encode()).hexdigest()
                         for s, items in splits.items()},
        "peak_indices": {i: sorted(peak[i]) for i in ids},
        "results": {},
    }
    rows, cache = [], {}
    for step, (stage, pct, policy, group, seed) in enumerate(plan, 1):
        case_id = f"{stage}_{pct}_{policy}_{group}" + (f"_{seed}" if seed is not None else "")
        budget = {i: width for i in ids} if group == "A0" else allocate(k99, width, pct, policy)
        indices = mask_for(group, seed, ranks, budget)
        total = sum(budget.values())
        key = (group, seed, tuple(budget.items()))
        extra = {i: len(peak[i].difference(ranks["rms"][i][:budget[i]])) for i in ids}
        record = dict(part=stage, requested_pct=pct, policy=policy, group=group, seed=seed,
                      actual_pct=100 * (1 - total / (len(ids) * width)),
                      global_ffn_pct=100 * (len(ids) * width - total) / (len(layers) * width))
        row = dict(case=case_id, **record)
        record.update(kept_indices=indices, kept_channels=budget, extra_max_channels=extra)
        if group == "A0":
            record.update(baseline, eff_lambda={})
            if part != "scan":
                record["independent_outputs"] = independent(model, tokenizer, splits["regression"], data)
        elif key in cache:
            prior = report["results"][cache[key]]
            record.update(reused_from=cache[key], regression=prior["regression"], eff_lambda=prior["eff_lambda"])
        else:
            with intervention(model, modules, original, group, indices, inputs, targets,
                              seqs["calibration"], exp["ridge_lambda"]) as lambdas:
                record["eff_lambda"] = lambdas
                for split in (splits if stage == "fixed" else ["regression"]):
                    record[split] = _evaluate_model_against_ref(model, ids, seqs[split], *refs[split])[0]
                if stage == "fixed":
                    record["independent_outputs"] = independent(model, tokenizer, splits["regression"], data)
            cache[key] = case_id

        report["results"][case_id] = record
        row.update({metric: record["regression"][metric] for metric in METRICS})
        rows.append(row)
        with (out / "exp05_progress.jsonl").open("a", encoding="utf-8") as progress:
            progress.write(json.dumps({case_id: record}, ensure_ascii=False, allow_nan=False) + "\n")
        print(f"[{step}/{len(plan)}] {case_id} KL={row['logits_kl']:.6g} "
              f"Top1={row['top1_agreement']:.2%}", flush=True)

    report["evaluation_seconds"] = round(time.monotonic() - start, 2)
    export_tables(out, rows)
    write_json(out / "exp05_summary.json", report)
    return report


def main():
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/exp05_3b.yaml")
    parser.add_argument("--model-dir")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--part", choices=["fixed", "scan", "all"], default="all")
    parser.add_argument("--dry-run", action="store_true", help="Validate plan and data without loading weights")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.model_dir:
        config["model"]["path"] = args.model_dir
    config["output"]["root_dir"] = os.environ.get("RUNS_ROOT") or config["output"]["root_dir"]
    if args.dry_run:
        print("Splits:", {s: len(rows) for s, rows in probes(config["data"]).items()})
        print("Cases including A0:", len(list(cases(config["experiment"], args.part))))
        print("Model:", config["model"]["path"])
        return

    import torch
    import transformers
    from src.analysis.redundancy_probe import _resolve_dtype

    if args.run_name in ("", ".", "..") or Path(args.run_name).name != args.run_name:
        parser.error("run-name must be a single directory name")
    out = Path(config["output"]["root_dir"]) / args.run_name
    out.mkdir(parents=True, exist_ok=False)
    config["versions"] = {"torch": str(torch.__version__), "transformers": transformers.__version__}
    write_json(out / "resolved_config.json", config)
    path = config["model"]["path"]
    tokenizer = transformers.AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, torch_dtype=_resolve_dtype(config["model"]["dtype"]),
        device_map={"": 0 if torch.cuda.is_available() else "cpu"},
    )
    with torch.no_grad():
        evaluate(model, tokenizer, config, args.part, out)
    print(f"Completed: {out}")


if __name__ == "__main__":
    main()
