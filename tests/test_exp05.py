"""Plan tests need only Python. The end-to-end test uses a tiny local torch model."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.analysis.exp05 import allocate, cases, evaluate, fresh_inputs, mask_for, probes

try:
    import torch
    import yaml
except ImportError:
    torch = None


class ExperimentPlan(unittest.TestCase):
    def test_equal_totals_rounding_and_caps(self):
        k99 = {1: 1496, 2: 1889, 3: 4110, 4: 4712}
        for rate in [60, 72.17, 78, 82, 86, 90, 93, 95]:
            a = allocate(k99, 11008, rate, "k99")
            b = allocate(k99, 11008, rate, "equal")
            self.assertEqual(sum(a.values()), round(44032 * (1 - rate / 100)))
            self.assertEqual(sum(a.values()), sum(b.values()))
            self.assertLessEqual(max(b.values()) - min(b.values()), 1)
            self.assertLess(a[1], a[4])
        self.assertEqual(allocate({1: 10, 2: 1}, 10, 25, "k99"), {1: 10, 2: 5})
        self.assertEqual(allocate({1: 10, 2: 1}, 10, 90, "k99"), {1: 1, 2: 1})

    def test_plan_and_pairing(self):
        exp = dict(seeds=list(range(5)), anchor_pct=72.17, scan_pct=[60, 72.17, 78, 82, 86, 90, 93, 95])
        plan = list(cases(exp, "all"))
        self.assertEqual(len(plan), 127)
        self.assertEqual(len(set(plan)), len(plan))
        self.assertEqual({g for p, _, _, g, _ in plan if p == "fixed"},
                         {"A1", "A6", "A7", "A8", "A9", "A10"})
        for seed in exp["seeds"]:
            ranks = {seed: {1: [2, 0, 1]}}
            for g in ("A1", "A9"):
                self.assertIn(("fixed", 72.17, "k99", g, seed), plan)
                self.assertEqual(mask_for(g, seed, ranks, {1: 2}), {1: [0, 2]})

    def test_reject_same_prompt_in_different_domains(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = {}
            for split in ("calibration", "regression"):
                file = Path(tmp) / (split + ".json")
                file.write_text(json.dumps({split: ["same"]}), encoding="utf-8")
                data[split + "_path"] = str(file)
            with self.assertRaises(ValueError):
                probes(data)


@unittest.skipIf(torch is None, "requires torch and PyYAML")
class TinyExperiment(unittest.TestCase):
    def test_full_plan_restores_weights_and_recollects_inputs(self):
        nn = torch.nn

        class Tokenizer:
            pad_token_id = eos_token_id = 0

            def __call__(self, texts, **kwargs):
                batch = [texts] if isinstance(texts, str) else texts
                ids = torch.tensor([[1, len(p) % 6 + 1, 2] for p in batch])
                return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

            def batch_decode(self, ids, **kwargs):
                return [str(row.tolist()) for row in ids]

        class Backbone(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.Embedding(8, 6)
                self.layers = nn.ModuleList()
                for _ in range(5):
                    layer = nn.Module()
                    layer.mlp = nn.Module()
                    layer.mlp.up_proj = nn.Linear(6, 32, bias=False)
                    layer.mlp.down_proj = nn.Linear(32, 6, bias=False)
                    self.layers.append(layer)

            def forward(self, input_ids, **kwargs):
                x = self.emb(input_ids)
                for layer in self.layers:
                    x = x + layer.mlp.down_proj(layer.mlp.up_proj(x).tanh())
                return x

        class TinyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = Backbone()
                self.head = nn.Linear(6, 8)

            def forward(self, **kwargs):
                return SimpleNamespace(logits=self.head(self.model(**kwargs)))

            def generate(self, input_ids, **kwargs):
                token = self(input_ids=input_ids).logits[:, -1].argmax(-1, keepdim=True)
                return torch.cat((input_ids, token), 1)

        config = yaml.safe_load(Path("configs/exp05_3b.yaml").read_text(encoding="utf-8"))
        torch.manual_seed(42)
        model = TinyModel()
        before = {k: v.clone() for k, v in model.state_dict().items()}
        for split in ("calibration", "regression"):
            config["data"][split + "_path"] = split + ".json"
        original_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, original_threads)
        torch.set_num_threads(1)
        observed = []

        def observe(model, module, seqs, device):
            name = "model.layers.1.mlp.down_proj.weight"
            self.assertFalse(torch.equal(model.state_dict()[name], before[name]))
            observed.append(module)
            return fresh_inputs(model, module, seqs, device)

        with tempfile.TemporaryDirectory() as tmp, torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
            out = Path(tmp)
            for split in ("calibration", "regression"):
                path = out / config["data"][split + "_path"]
                path.write_text(json.dumps({split: [split, split + "xy"]}), encoding="utf-8")
                config["data"][split + "_path"] = str(path)
            with patch("src.analysis.exp05.fresh_inputs", side_effect=observe):
                evaluate(model, Tokenizer(), config, "all", out)
            results = json.loads((out / "exp05_summary.json").read_text())["results"]
            self.assertEqual(len(results), 127)
            self.assertEqual(len(observed), 3)
            self.assertEqual(sum("independent_outputs" in r for r in results.values()), 15)
            for seed in config["experiment"]["seeds"]:
                a1 = results[f"fixed_72.17_k99_A1_{seed}"]
                a9 = results[f"fixed_72.17_k99_A9_{seed}"]
                self.assertEqual(a1["kept_indices"], a9["kept_indices"])
                self.assertEqual(len(a9["eff_lambda"]), 4)
            a6 = results["fixed_72.17_k99_A6"]
            a10 = results["fixed_72.17_k99_A10"]
            self.assertEqual(a6["kept_indices"], a10["kept_indices"])
            self.assertEqual(a6["eff_lambda"]["1"], a10["eff_lambda"]["1"])
            self.assertEqual(len(a10["regression"]["per_layer"]), 4)
            self.assertEqual(results["scan_72.17_k99_A6"]["regression"], a6["regression"])
            self.assertEqual(len(a6["extra_max_channels"]), 4)
            for key, value in model.state_dict().items():
                self.assertTrue(torch.equal(before[key], value))
