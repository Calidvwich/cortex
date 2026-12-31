"""Download open datasets from ModelScope and freeze deterministic V2 splits.

Uses ModelScope MsDataset (fast and reliable in China / PlatforMax without HF 429
or timeout issues) and caches downloaded datasets under --cache-dir.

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
from typing import Any, Dict, List, Sequence, Tuple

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
    choices = item.get("choices")
    if isinstance(choices, (list, tuple)) and len(choices) >= 4:
        labels = ["A", "B", "C", "D"]
        opts = "\n".join(f"{labels[i]}. {choices[i]}" for i in range(4))
        q = item.get("question") or item.get("input") or ""
    else:
        q = item.get("question") or item.get("input") or ""
        opts = "\n".join(
            f"{k}. {item[k]}" for k in ("A", "B", "C", "D") if k in item
        )
    return f"Answer the following multiple-choice question with brief reasoning and the final option letter.\n\nQuestion: {q}\n{opts}"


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


def _ms_load_first(candidates: Sequence[Tuple[str, str | None]], split: str | None, cache_dir: Path):
    """Try loading a dataset from ModelScope across candidate (repo_id, subset_name) pairs."""
    from modelscope.msdatasets import MsDataset

    last_err: Exception | None = None
    for repo_id, subset in candidates:
        try:
            kwargs: Dict[str, Any] = {"cache_dir": str(cache_dir)}
            if subset is not None:
                kwargs["subset_name"] = subset
            if split is not None:
                kwargs["split"] = split
            ds = MsDataset.load(repo_id, **kwargs)
            return ds, repo_id, subset
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"All ModelScope candidates failed for split={split}: {candidates}; last error: {last_err}")


def _to_rows(ds) -> List[Dict[str, Any]]:
    if hasattr(ds, "to_hf_dataset"):
        try:
            return list(ds.to_hf_dataset())
        except Exception:
            pass
    return [dict(x) for x in ds]


def build_v2_splits(
    cache_dir: Path,
    out_dir: Path,
    local_probes_dir: Path,
    model_dir: str | None = None,
    seed: int = 2026,
) -> Path:
    verify_disjoint_subjects()
    os.environ["MODELSCOPE_CACHE"] = str(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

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

    # 1) GSM8K
    try:
        print("[v2] Loading GSM8K from ModelScope...", flush=True)
        gsm_cands = [("modelscope/gsm8k", "main"), ("AI-ModelScope/gsm8k", "main"), ("openai-mirror/gsm8k", "main")]
        ds_tr, rid, _ = _ms_load_first(gsm_cands, "train", cache_dir)
        ds_te, _, _ = _ms_load_first([(rid, "main")], "test", cache_dir)
        gsm_train = _to_rows(ds_tr)
        gsm_test = _to_rows(ds_te)
        rng.shuffle(gsm_train)
        for row in gsm_train[:220]:
            add_rec(cal_records, "gsm8k", "math", "gsm8k", row["question"], row.get("answer", ""))
        for row in gsm_train[220:250]:
            add_rec(val_records, "gsm8k", "math", "gsm8k", row["question"], row.get("answer", ""))
        for row in gsm_test[:50]:
            add_rec(held_records, "gsm8k", "math", "gsm8k_test", row["question"], row.get("answer", ""))
        source_status["gsm8k"] = {"repo": rid, "train_total": len(gsm_train), "test_total": len(gsm_test)}
    except Exception as exc:
        print(f"[v2] Warning: GSM8K failed: {exc}", flush=True)
        source_status["gsm8k"] = {"error": str(exc)}

    # 2) MBPP
    try:
        print("[v2] Loading MBPP from ModelScope...", flush=True)
        mbpp_cands = [
            ("modelscope/mbpp", "sanitized"),
            ("modelscope/mbpp", "full"),
            ("modelscope/mbpp", None),
            ("opencompass/mbpp", None),
            ("evalscope/mbpp", None),
        ]
        ds_tr, rid, sub = _ms_load_first(mbpp_cands, "train", cache_dir)
        mbpp_train = _to_rows(ds_tr)
        rng.shuffle(mbpp_train)
        for row in mbpp_train[:160]:
            q = row.get("prompt") or row.get("text") or ""
            add_rec(cal_records, "mbpp", "coding", "mbpp", f"Write a Python solution for the following task:\n{q}", str(row.get("code", "")))
        for row in mbpp_train[160:190]:
            q = row.get("prompt") or row.get("text") or ""
            add_rec(val_records, "mbpp", "coding", "mbpp", f"Write a Python solution for the following task:\n{q}", str(row.get("code", "")))
        try:
            ds_te, _, _ = _ms_load_first([(rid, sub)], "test", cache_dir)
            for row in _to_rows(ds_te)[:50]:
                q = row.get("prompt") or row.get("text") or ""
                add_rec(held_records, "mbpp", "coding", "mbpp_test", f"Write a Python solution for the following task:\n{q}", str(row.get("code", "")))
        except Exception:
            pass
        source_status["mbpp"] = {"repo": rid, "subset": sub, "train_total": len(mbpp_train)}
    except Exception as exc:
        print(f"[v2] Warning: MBPP failed: {exc}", flush=True)
        source_status["mbpp"] = {"error": str(exc)}

    # 3) WikiText-2
    try:
        print("[v2] Loading WikiText-2 from ModelScope...", flush=True)
        wiki_cands = [
            ("modelscope/wikitext", "wikitext-2-raw-v1"),
            ("modelscope/wikitext", "wikitext-2-v1"),
            ("wikitext", "wikitext-2-raw-v1"),
            ("wikitext", "wikitext-2-v1"),
        ]
        ds_tr, rid, sub = _ms_load_first(wiki_cands, "train", cache_dir)
        ds_va, _, _ = _ms_load_first([(rid, sub)], "validation", cache_dir)
        ds_te, _, _ = _ms_load_first([(rid, sub)], "test", cache_dir)
        wiki_tr = [r["text"].strip() for r in _to_rows(ds_tr) if len(r.get("text", "").strip()) >= 240]
        wiki_va = [r["text"].strip() for r in _to_rows(ds_va) if len(r.get("text", "").strip()) >= 240]
        wiki_te = [r["text"].strip() for r in _to_rows(ds_te) if len(r.get("text", "").strip()) >= 240]
        rng.shuffle(wiki_tr)
        for para in wiki_tr[:200]:
            add_rec(cal_records, "wikitext2", "language_context", "wikitext2", f"Summarize the key facts from the following passage:\n\n{para[:1200]}")
        for para in wiki_va[:25]:
            add_rec(val_records, "wikitext2", "language_context", "wikitext2", f"Summarize the key facts from the following passage:\n\n{para[:1200]}")
        for para in wiki_te[:30]:
            add_rec(held_records, "wikitext2", "language_context", "wikitext2_test", f"Summarize the key facts from the following passage:\n\n{para[:1200]}")
        source_status["wikitext2"] = {"repo": rid, "subset": sub, "train_paras": len(wiki_tr)}
    except Exception as exc:
        print(f"[v2] Warning: WikiText-2 failed: {exc}", flush=True)
        source_status["wikitext2"] = {"error": str(exc)}

    # 4) MMLU (per-subject loading from ModelScope, strictly disjoint cal/val vs heldout)
    print("[v2] Loading MMLU subjects from ModelScope...", flush=True)
    mmlu_loaded = []
    for subj in MMLU_CAL_VAL_SUBJECTS + MMLU_HELDOUT_SUBJECTS:
        try:
            ds_te, rid, _ = _ms_load_first([("modelscope/mmlu", subj), ("cais/mmlu", subj)], "test", cache_dir)
            rows_te = _to_rows(ds_te)
            rng.shuffle(rows_te)
            mmlu_loaded.append(subj)
            if subj in MMLU_CAL_VAL_SUBJECTS:
                for row in rows_te[:22]:
                    add_rec(cal_records, "mmlu", "knowledge_logic", subj, _format_mmlu_prompt(row), str(row.get("answer", "")))
                try:
                    ds_va, _, _ = _ms_load_first([(rid, subj)], "validation", cache_dir)
                    for row in _to_rows(ds_va)[:3]:
                        add_rec(val_records, "mmlu", "knowledge_logic", subj, _format_mmlu_prompt(row), str(row.get("answer", "")))
                except Exception:
                    for row in rows_te[22:25]:
                        add_rec(val_records, "mmlu", "knowledge_logic", subj, _format_mmlu_prompt(row), str(row.get("answer", "")))
            else:
                for row in rows_te[:15]:
                    add_rec(held_records, "mmlu_heldout", "unseen_domain", subj, _format_mmlu_prompt(row), str(row.get("answer", "")))
        except Exception as exc:
            print(f"[v2] Warning: MMLU/{subj} failed: {exc}", flush=True)
    source_status["mmlu"] = {"loaded_subjects": mmlu_loaded}

    # 5) C-Eval Chinese subjects
    print("[v2] Loading C-Eval subjects from ModelScope...", flush=True)
    ceval_loaded = []
    for subj in CEVAL_CAL_VAL_SUBJECTS + CEVAL_HELDOUT_SUBJECTS:
        try:
            ds_va, rid, _ = _ms_load_first([("modelscope/ceval-exam", subj), ("ceval/ceval-exam", subj)], "val", cache_dir)
            val_rows = _to_rows(ds_va)
            ceval_loaded.append(subj)
            if subj in CEVAL_CAL_VAL_SUBJECTS:
                for row in val_rows[:18]:
                    add_rec(cal_records, "ceval", "zh_knowledge_reasoning", subj, _format_ceval_prompt(row), str(row.get("answer", "")))
                try:
                    ds_dv, _, _ = _ms_load_first([(rid, subj)], "dev", cache_dir)
                    for row in _to_rows(ds_dv)[:3]:
                        add_rec(val_records, "ceval", "zh_knowledge_reasoning", subj, _format_ceval_prompt(row), str(row.get("answer", "")))
                except Exception:
                    pass
            else:
                for row in val_rows[:12]:
                    add_rec(held_records, "ceval_heldout", "zh_unseen_domain", subj, _format_ceval_prompt(row), str(row.get("answer", "")))
        except Exception as exc:
            print(f"[v2] Warning: C-Eval/{subj} failed: {exc}", flush=True)
    source_status["ceval"] = {"loaded_subjects": ceval_loaded}

    # 6) Built-in Cortex probes
    if local_probes_dir.exists():
        local_dict = load_domain_probes(local_probes_dir)
        for domain, prompts in local_dict.items():
            for p in prompts:
                add_rec(cal_records, "cortex_probes", domain, domain, p)
        source_status["cortex_probes"] = {k: len(v) for k, v in local_dict.items()}

    if len(cal_records) < 100 or len(val_records) < 20:
        raise RuntimeError(
            f"Too few records downloaded (cal={len(cal_records)}, val={len(val_records)}). Check source_status: {source_status}"
        )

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
    parser = argparse.ArgumentParser(description="Download and freeze V2 multi-capability datasets from ModelScope")
    parser.add_argument("--cache-dir", default="/opt/data/private/cortex_workspace/data/ms_cache")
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
