"""Phase 0 / 1.5 CPU-only unit tests for Cortex blackboard, sandbox, probes, and metrics."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from src.analysis.redundancy_probe import (
    compute_conditional_sharing,
    effective_energy_counts,
    load_domain_probes,
)
from src.cortex.blackboard import TaskBlackboard, run_python_sandbox
from src.eval.regression import extract_json_object, nll_to_ppl, validate_required_keys


class TestPhase0Scaffold(unittest.TestCase):
    def test_extensible_domain_probes_load(self) -> None:
        probes = load_domain_probes(Path("data/probes"))
        expected = {
            "intent_json",
            "math",
            "coding",
            "verify",
            "reasoning_plan",
            "search_qa",
            "writing_summarize",
            "tool_use",
        }
        self.assertTrue(expected.issubset(set(probes.keys())))
        for key in expected:
            self.assertGreaterEqual(len(probes[key]), 2)

    def test_scale_invariant_metric_helpers(self) -> None:
        # 2 dominant channels + 8 tiny channels
        scores = [50.0, 45.0] + [0.625] * 8
        k = effective_energy_counts(scores, [0.90, 0.95, 0.99])
        self.assertEqual(k["k90"], 2)
        self.assertEqual(k["k95"], 2)
        self.assertGreaterEqual(k["k99"], 8)

        # Conditional sharing: 0.846248 / (1 - 0.116622) ~= 0.957968
        cond = compute_conditional_sharing(0.116622, 0.846248)
        self.assertAlmostEqual(cond, 0.957968, places=4)

    def test_duplicate_domain_merge_and_heldout_disjoint(self) -> None:
        # Ensure duplicate keys across JSON files merge instead of overwriting
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir)
            (p / "a.json").write_text('{"math": ["q1"]}', encoding="utf-8")
            (p / "b.json").write_text('{"math": ["q2"], "logic": ["q3"]}', encoding="utf-8")
            merged = load_domain_probes(p)
            self.assertEqual(merged["math"], ["q1", "q2"])
            self.assertEqual(merged["logic"], ["q3"])

        cal = load_domain_probes(Path("data/probes"))
        held = load_domain_probes(Path("data/probes_heldout"))
        self.assertEqual(set(cal.keys()).intersection(set(held.keys())), set())
        self.assertGreaterEqual(len(held), 4)

    def test_swiglu_pair_scale_invariance(self) -> None:
        # Verify c_i = |a_i| * ||W_d[:, i]||_2 is invariant under W_u' = c*W_u, W_d' = (1/c)*W_d
        import math

        a_orig = 0.20
        w_col_orig = [0.6, 0.8]  # norm = 1.0
        c_scale = 0.1
        a_scaled = a_orig * c_scale
        w_col_scaled = [v / c_scale for v in w_col_orig]

        contrib_orig = abs(a_orig) * math.sqrt(sum(v * v for v in w_col_orig))
        contrib_scaled = abs(a_scaled) * math.sqrt(sum(v * v for v in w_col_scaled))
        self.assertAlmostEqual(contrib_orig, contrib_scaled, places=12)

    def test_blackboard_roundtrip(self) -> None:
        bb = TaskBlackboard(task_id="t001", raw_query="Solve x^2=9 in Python")
        bb.record_turn("intent", "route", {"next_agent": "math"})
        bb.math_spec = {"equation": "x^2 = 9", "solutions": [-3, 3]}
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "t001.json"
            bb.save(path)
            loaded = TaskBlackboard.load(path)
            self.assertEqual(loaded.task_id, "t001")
            self.assertEqual(loaded.math_spec["solutions"], [-3, 3])
            self.assertEqual(len(loaded.history), 1)
            self.assertEqual(loaded.history[0].agent, "intent")

    def test_python_sandbox_exec(self) -> None:
        res = run_python_sandbox("print(sum(range(1, 11)))", timeout_sec=5)
        self.assertEqual(res["returncode"], 0)
        self.assertFalse(res["timed_out"])
        self.assertEqual(res["stdout"].strip(), "55")

    def test_json_regression_helpers(self) -> None:
        raw = 'Here is the plan:\n```json\n{"next_agent": "math", "passed": true}\n```'
        obj, err = extract_json_object(raw)
        self.assertIsNone(err)
        self.assertEqual(obj["next_agent"], "math")

        ok, _, msg = validate_required_keys(raw, ["next_agent", "passed"])
        self.assertTrue(ok, msg)

        ok_missing, _, _ = validate_required_keys(raw, ["next_agent", "missing_key"])
        self.assertFalse(ok_missing)
        self.assertAlmostEqual(nll_to_ppl(0.0), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
