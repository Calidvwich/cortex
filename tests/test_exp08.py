"""Unit tests for Exp-08 greedy global schedule allocator and objective free-gen scorer."""

from __future__ import annotations

import unittest

from src.analysis.exp08_full_atlas import greedy_global_schedule, score_free_generation


class TestExp08Helpers(unittest.TestCase):
    def test_greedy_schedule_prefers_cheaper_layers_and_protects_anchors(self) -> None:
        # Layer 0 & 3 protected; Layer 1 very cheap, Layer 2 expensive
        per_layer_kl = {
            0: {20.0: 0.001, 50.0: 0.002},
            1: {20.0: 0.001, 50.0: 0.003, 80.0: 0.010},
            2: {20.0: 0.050, 50.0: 0.200, 80.0: 0.900},
            3: {20.0: 0.001, 50.0: 0.002},
        }
        sched = greedy_global_schedule(per_layer_kl, [20.0, 50.0, 80.0], target_global_pct=20.0, protected_layers=(0, 3))
        self.assertEqual(sched[0], 0.0)
        self.assertEqual(sched[3], 0.0)
        self.assertEqual(sched[1], 80.0)
        self.assertEqual(sched[2], 0.0)
        self.assertAlmostEqual(sum(sched.values()) / 4.0, 20.0)

    def test_score_free_generation_gsm8k_and_mcq(self) -> None:
        recs = [
            {"id": "1", "source": "gsm8k", "subject": "gsm8k", "reference": "Work... #### 42"},
            {"id": "2", "source": "mmlu_heldout", "subject": "physics", "reference": "2"},
            {"id": "3", "source": "ceval_heldout", "subject": "law", "reference": "B"},
        ]
        outs = [
            "Step 1: 6 * 7 = 42. Therefore the final answer is 42.",
            "By conservation of energy, the answer is C.",
            "综合以上法条分析，正确答案为：B。",
        ]
        res = score_free_generation(recs, outs)
        self.assertEqual(res["summary"]["gsm8k_acc"], 1.0)
        self.assertEqual(res["summary"]["mcq_acc"], 1.0)


if __name__ == "__main__":
    unittest.main()
