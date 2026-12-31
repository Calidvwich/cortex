"""Download full open datasets and freeze deterministic V2 Calibration / Validation / Held-out splits.

Datasets (all ungated, cached in full under --cache-dir):
  1. openai/gsm8k (main)
  2. google-research-datasets/mbpp (sanitized)
  3. Salesforce/wikitext (wikitext-2-raw-v1)
  4. cais/mmlu (all; strictly partitioned by disjoint subject families)
  5. ceval/ceval-exam (selected Chinese subjects; disjoint subject families)
  6. Local Cortex probes (data/probes/)

Outputs under --out-dir:
  - calibration.jsonl (shuffled deterministically so prefix slices form nested 3k/12k/30k/60k token budgets)
  - validation.jsonl  (disjoint validation split for hyperparameter / method selection)
  - heldout.jsonl     (strictly disjoint unseen subjects + test splits; never used for selection)
  - manifest.json     (counts, exact Qwen2.5 token totals if --model-dir given, subjects, SHA256)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Sequence

from src.analysis.redundancy_probe import load_domain_probes


# Strictly disjoint MMLU subject families: held-out subjects NEVER appear in calibration or validation.
MMLU_CAL_VAL_SUBJECTS = [
    "abstract_algebra",
    "college_computer_science",
    "college_mathematics",
    "computer_security",
    "conceptual_physics",
    "elementary_mathematics",
    "high_school_computer_science",
    "high_school_mathematics",
    "high_school_statistics",
    "logical_fallacies",
    "machine_learning",
    "philosophy",
    "world_religions",
    "global_facts",
    "miscellaneous",
]

MMLU_HELDOUT_SUBJECTS = [
    "college_physics",
    "professional_accounting",
    "professional_law",
    "clinical_knowledge",
    "formal_logic",
    "econometrics",
]

CEVAL_CAL_VAL_SUBJECTS = [
    "computer_network",
    "operating_system",
    "discrete_mathematics",
    "high_school_mathematics",
    "logic",
    "chinese_language_and_literature",
]

CEVAL_HELDOUT_SUBJECTS = [
    "college_physics",
    "accountant",
    "law",
    "clinical_medicine",
]


def verify_disjoint_subjects() -> None:
    if set(MMLU_CAL_VAL_SUBJECTS).intersection(MMLU_HELDOUT_SUBJECTS):
        raise ValueError("MMLU cal/val and heldout subjects overlap!")
    if set(CEVAL_CAL_VAL_SUBJECTS).intersection(CEVAL_HELDOUT_SUBJECTS):
        raise ValueError("C-Eval cal/val and heldout subjects overlap!")


def _format_mmlu_prompt(item: Dict[str, Any]) -> str:
    choices = item.get("choices", [])
    labels = ["A", "B", "C", "D"]
    opts = "\n".join(f"{labels[i]}. {choices[i]}" for i in range(min(len(choices), 4)))
    return f"Answer the following multiple-choice question with brief reasoning and the final option letter.\n\nQuestion: {item['question']}\n{opts}"


def _format_ceval_prompt(item: Dict[str, Any]) -> str:
    return (
        f"请简要推理并给出下列单选题的正确选项字母。\n\n题目：{item['question']}\n"
        f"A. {item['A']}\nB. {item['B']}\nC. {item['C']}\nD. {item['D']}"
    )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_jsonl(path: Path, records: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def build_v2_splits(
    cache_dir: Path,
    out_dir: Path,
    local_probes_dir: Path,
    model_dir: str | None = None,
    seed: int = 2026,
) -> Path:
    verify_disjoint_subjects()
    os.environ.setdefault("HF_ENDPOINT", "https://huggingface.co")
    os.environ["HF_DATASETS_CACHE"] = str(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    from datasets import load_dataset

    rng = random.Random(seed)
    cal_records: List[Dict[str, Any]] = []
    val_records: List[Dict[str, Any]] = []
    held_records: List[Dict[str, Any]] = []
    source_status: Dict[str, Any] = {}

    def add_rec(bucket: List[Dict[str, Any]], source: str, capability: str, subject: str, prompt: str, reference: str = "") -> None:
        text = prompt.strip()
        if not text:
            return
        bucket.append(
            {
                "id": f"{source}_{subject}_{len(bucket):05d}",
                "source": source,
                "capability": capability,
                "subject": subject,
                "prompt": text,
                "reference": reference,
            }
        )

    # 1) GSM8K (full download)
    print("[v2] Loading openai/gsm8k (main)...", flush=True)
    gsm = load_dataset("openai/gsm8k", "main", cache_dir=str(cache_dir))
    gsm_train = list(gsm["train"])
    gsm_test = list(gsm["test"])
    rng.shuffle(gsm_train)
    for row in gsm_train[:180]:
        add_rec(cal_records, "gsm8k", "math", "gsm8k", row["question"], row["answer"])
    for row in gsm_train[180:210]:
        add_rec(val_records, "gsm8k", "math", "gsm8k", row["question"], row["answer"])
    for row in gsm_test[:50]:
        add_rec(held_records, "gsm8k", "math", "gsm8k_test", row["question"], row["answer"])
    source_status["gsm8k"] = {"train_total": len(gsm_train), "test_total": len(gsm_test)}

    # 2) MBPP sanitized (full download)
    print("[v2] Loading google-research-datasets/mbpp (sanitized)...", flush=True)
    mbpp = load_dataset("google-research-datasets/mbpp", "sanitized", cache_dir=str(cache_dir))
    mbpp_train = list(mbpp["train"])
    mbpp_val = list(mbpp["validation"])
    mbpp_test = list(mbpp["test"])
    for row in mbpp_train:
        add_rec(cal_records, "mbpp", "coding", "mbpp", f"Write a Python solution for the following task:\n{row['prompt']}", row.get("code", ""))
    for row in mbpp_val[:30]:
        add_rec(val_records, "mbpp", "coding", "mbpp", f"Write a Python solution for the following task:\n{row['prompt']}", row.get("code", ""))
    for row in mbpp_test[:50]:
        add_rec(held_records, "mbpp", "coding", "mbpp_test", f"Write a Python solution for the following task:\n{row['prompt']}", row.get("code", ""))
    source_status["mbpp"] = {"train_total": len(mbpp_train), "val_total": len(mbpp_val), "test_total": len(mbpp_test)}

    # 3) WikiText-2 raw (full download)
    print("[v2] Loading Salesforce/wikitext (wikitext-2-raw-v1)...", flush=True)
    wiki = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", cache_dir=str(cache_dir))
    wiki_train_paras = [r["text"].strip() for r in wiki["train"] if len(r["text"].strip()) >= 240]
    wiki_val_paras = [r["text"].strip() for r in wiki["validation"] if len(r["text"].strip()) >= 240]
    wiki_test_paras = [r["text"].strip() for r in wiki["test"] if len(r["text"].strip()) >= 240]
    rng.shuffle(wiki_train_paras)
    for para in wiki_train_paras[:160]:
        add_rec(cal_records, "wikitext2", "language_context", "wikitext2", f"Summarize the key facts from the following passage:\n\n{para[:1200]}")
    for para in wiki_val_paras[:25]:
        add_rec(val_records, "wikitext2", "language_context", "wikitext2", f"Summarize the key facts from the following passage:\n\n{para[:1200]}")
    for para in wiki_test_paras[:30]:
        add_rec(held_records, "wikitext2", "language_context", "wikitext2_test", f"Summarize the key facts from the following passage:\n\n{para[:1200]}")
    source_status["wikitext2"] = {"train_paras": len(wiki_train_paras), "val_paras": len(wiki_val_paras), "test_paras": len(wiki_test_paras)}

    # 4) MMLU (full download via 'all', strictly split by subject)
    print("[v2] Loading cais/mmlu (all)...", flush=True)
    mmlu = load_dataset("cais/mmlu", "all", cache_dir=str(cache_dir))
    mmlu_test = list(mmlu["test"])
    mmlu_val = list(mmlu["validation"])
    cal_subj_set = set(MMLU_CAL_VAL_SUBJECTS)
    held_subj_set = set(MMLU_HELDOUT_SUBJECTS)

    mmlu_by_subj: Dict[str, List[Dict[str, Any]]] = {}
    for row in mmlu_test:
        subj = row["subject"]
        if subj in cal_subj_set or subj in held_subj_set:
            mmlu_by_subj.setdefault(subj, []).append(row)

    for subj in MMLU_CAL_VAL_SUBJECTS:
        items = mmlu_by_subj.get(subj, [])
        rng.shuffle(items)
        for row in items[:20]:
            add_rec(cal_records, "mmlu", "knowledge_logic", subj, _format_mmlu_prompt(row), str(row["answer"]))

    mmlu_val_by_subj: Dict[str, List[Dict[str, Any]]] = {}
    for row in mmlu_val:
        if row["subject"] in cal_subj_set:
            mmlu_val_by_subj.setdefault(row["subject"], []).append(row)
    for subj in MMLU_CAL_VAL_SUBJECTS:
        for row in mmlu_val_by_subj.get(subj, [])[:3]:
            add_rec(val_records, "mmlu", "knowledge_logic", subj, _format_mmlu_prompt(row), str(row["answer"]))

    for subj in MMLU_HELDOUT_SUBJECTS:
        items = mmlu_by_subj.get(subj, [])
        rng.shuffle(items)
        for row in items[:15]:
            add_rec(held_records, "mmlu_heldout", "unseen_domain", subj, _format_mmlu_prompt(row), str(row["answer"]))
    source_status["mmlu"] = {"test_total": len(mmlu_test), "val_total": len(mmlu_val)}

    # 5) C-Eval Chinese subjects (optional graceful fallback if mirror blocks a subset)
    ceval_loaded = []
    for subj in CEVAL_CAL_VAL_SUBJECTS + CEVAL_HELDOUT_SUBJECTS:
        try:
            ds = load_dataset("ceval/ceval-exam", subj, cache_dir=str(cache_dir))
            ceval_loaded.append(subj)
            val_rows = list(ds["val"])
            dev_rows = list(ds["dev"])
            if subj in CEVAL_CAL_VAL_SUBJECTS:
                for row in val_rows[:18]:
                    add_rec(cal_records, "ceval", "zh_knowledge_reasoning", subj, _format_ceval_prompt(row), str(row.get("answer", "")))
                for row in dev_rows[:3]:
                    add_rec(val_records, "ceval", "zh_knowledge_reasoning", subj, _format_ceval_prompt(row), str(row.get("answer", "")))
            else:
                for row in val_rows[:12]:
                    add_rec(held_records, "ceval_heldout", "zh_unseen_domain", subj, _format_ceval_prompt(row), str(row.get("answer", "")))
        except Exception as exc:
            print(f"[v2] Warning: failed to load ceval/{subj}: {exc}", flush=True)
    source_status["ceval"] = {"loaded_subjects": ceval_loaded}

    # 6) Built-in Cortex probes (structured output, tool use, verification, planning)
    if local_probes_dir.exists():
        local_dict = load_domain_probes(local_probes_dir)
        for domain, prompts in local_dict.items():
            for p in prompts:
                add_rec(cal_records, "cortex_probes", domain, domain, p)
        source_status["cortex_probes"] = {k: len(v) for k, v in local_dict.items()}

    # Deterministic shuffle so prefix slices of calibration.jsonl form balanced nested subsets!
    rng.shuffle(cal_records)
    rng.shuffle(val_records)
    rng.shuffle(held_records)

    cal_path = out_dir / "calibration.jsonl"
    val_path = out_dir / "validation.jsonl"
    held_path = out_dir / "heldout.jsonl"
    _write_jsonl(cal_path, cal_records)
    _write_jsonl(val_path, val_records)
    _write_jsonl(held_path, held_records)

    token_stats: Dict[str, int] = {}
    if model_dir and Path(model_dir).exists():
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        for name, recs in (("calibration", cal_records), ("validation", val_records), ("heldout", held_records)):
            total_toks = 0
            for r in recs:
                msgs = [{"role": "user", "content": r["prompt"]}]
                txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                total_toks += len(tok.encode(txt))
            token_stats[name] = total_toks

    manifest = {
        "seed": seed,
        "counts": {
            "calibration": len(cal_records),
            "validation": len(val_records),
            "heldout": len(held_records),
        },
        "token_counts_chat_template": token_stats,
        "sha256": {
            "calibration.jsonl": _sha256_file(cal_path),
            "validation.jsonl": _sha256_file(val_path),
            "heldout.jsonl": _sha256_file(held_path),
        },
        "mmlu_cal_val_subjects": MMLU_CAL_VAL_SUBJECTS,
        "mmlu_heldout_subjects": MMLU_HELDOUT_SUBJECTS,
        "ceval_cal_val_subjects": CEVAL_CAL_VAL_SUBJECTS,
        "ceval_heldout_subjects": CEVAL_HELDOUT_SUBJECTS,
        "sources": source_status,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[v2] Frozen V2 splits -> {out_dir}", flush=True)
    print(json.dumps(manifest["counts"], indent=2), flush=True)
    if token_stats:
        print("Token counts (chat template):", json.dumps(token_stats, indent=2), flush=True)
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and freeze V2 multi-capability datasets")
    parser.add_argument("--cache-dir", default="/opt/data/private/cortex_workspace/data/hf_cache")
    parser.add_argument("--out-dir", default="/opt/data/private/cortex_workspace/data/v2_splits")
    parser.add_argument("--local-probes-dir", default="data/probes")
    parser.add_argument("--model-dir", default="/opt/data/private/cortex_workspace/models/Qwen2.5-3B-Instruct")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    build_v2_splits(
        cache_dir=Path(args.cache_dir),
        out_dir=Path(args.out_dir),
        local_probes_dir=Path(args.local_probes_dir),
        model_dir=args.model_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
