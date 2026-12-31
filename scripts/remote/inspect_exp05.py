"""Read an existing Exp-05 fixed/all summary with Python 3, without loading the model."""

import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    report = json.load(f)
rows = {(r["group"], r["seed"]): r for r in report["results"].values()
        if r["part"] in ("reference", "fixed")}
print(report["run_name"], report["split_sizes"])
print("group seed | KL cal/reg | layer: E_cal/E_reg @ eff_lambda")
for g in ("A6", "A10", "A1", "A9"):
    for seed in sorted(s for k, s in rows if k == g):
        r = rows[g, seed]
        if g == "A9" and r["kept_indices"] != rows["A1", seed]["kept_indices"]:
            raise ValueError(f"mask mismatch: {seed}")
        c, v = r["calibration"], r["regression"]
        print(g, seed, "|", c["logits_kl"], v["logits_kl"], "|", end=" ")
        for i in sorted(c["per_layer"], key=int):
            a, b = [x["per_layer"][i]["e_ffn"] for x in (c, v)]
            print(f"L{i}: {a:g}/{b:g} @ {r['eff_lambda'].get(i, '-')}", end="  ")
        print()
answers = {g: rows[g, None]["independent_outputs"] for g in ("A0", "A6", "A10")}
for n, q in enumerate(answers["A0"]):
    print("\n", n+1, q["domain"], q["prompt"])
    for g, items in answers.items():
        if items[n]["prompt"] != q["prompt"]:
            raise ValueError(f"prompt mismatch: {g} {n+1}")
        print(g, items[n]["output"], sep="\n")
