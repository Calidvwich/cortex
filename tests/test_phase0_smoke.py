"""Phase 0 CPU-only unit tests for Cortex blackboard, sandbox, probes, and regression helpers."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from src.cortex.blackboard import TaskBlackboard, run_python_sandbox
from src.eval.regression import extract_json_object, nll_to_ppl, validate_required_keys


class TestPhase0Scaffold(unittest.TestCase):
    def test_domain_probes_valid(self) -> None:
        probes_path = Path("data/probes/domain_probes.json")
        self.assertTrue(probes_path.exists())
        data = json.loads(probes_path.read_text(encoding="utf-8"))
        for key in ("intent_json", "math", "coding", "verify"):
            self.assertIn(key, data)
            self.assertGreaterEqual(len(data[key]), 2)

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
