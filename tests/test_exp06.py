"""Unit tests for Exp-06 mid-layer spectrum, equal-param budgets, merging, and ASVD."""

from __future__ import annotations

import unittest

from src.analysis.exp06_midlayer import (
    absorb_near_equivalent_channels,
    analyze_layer_spectrum,
    equal_param_channels,
    equal_param_rank,
    static_low_rank_weight,
    whitened_asvd_weight,
)

try:
    import torch
except ImportError:
    torch = None


class TestExp06Budgets(unittest.TestCase):
    def test_equal_param_rank_and_channels(self) -> None:
        # Qwen2.5-3B: d_model=2048, d_ff=11008 -> break-even rank = 1726.75
        self.assertEqual(equal_param_rank(11008, 2048, 20.0), 1381)
        self.assertEqual(equal_param_rank(11008, 2048, 35.0), 1122)
        self.assertEqual(equal_param_rank(11008, 2048, 50.0), 863)

        for pct in (20.0, 35.0, 50.0):
            r = equal_param_rank(11008, 2048, pct)
            self.assertLessEqual(r * (11008 + 2048), (1.0 - pct / 100.0) * 11008 * 2048)

        self.assertEqual(equal_param_channels(11008, 20.0), 8806)
        self.assertEqual(equal_param_channels(11008, 50.0), 5504)


@unittest.skipIf(torch is None, "requires torch")
class TestExp06Math(unittest.TestCase):
    def test_asvd_beats_static_svd_on_anisotropic_inputs(self) -> None:
        torch.manual_seed(0)
        # Highly anisotropic input X (strong energy in first 4 dims, weak in remaining 12)
        scale = torch.tensor([10.0] * 4 + [0.1] * 12)
        X = torch.randn(128, 16) * scale
        W = torch.randn(8, 16)
        Y = X @ W.T

        W_static = static_low_rank_weight(W, rank=4)
        W_asvd = whitened_asvd_weight(W, X, rank=4, damp=1e-6)

        err_static = (Y - X @ W_static.T).norm().item()
        err_asvd = (Y - X @ W_asvd.T).norm().item()
        self.assertLess(err_asvd, err_static * 0.25)

    def test_near_equivalent_absorption_exact_for_collinear_channel(self) -> None:
        torch.manual_seed(1)
        H = torch.randn(64, 6)
        # Make channel 5 strictly collinear with channel 0: h_5 = -2.5 * h_0
        H[:, 5] = -2.5 * H[:, 0]
        W_down = torch.randn(4, 6)
        Y_orig = H @ W_down.T

        keep = [0, 1, 2, 3, 4]
        W_abs, mean_cos = absorb_near_equivalent_channels(H, W_down, keep)
        Y_abs = H[:, keep] @ W_abs.T
        self.assertAlmostEqual(mean_cos, 1.0, places=5)
        self.assertLess((Y_orig - Y_abs).norm().item(), 1e-4)

    def test_spectrum_detects_massive_outlier(self) -> None:
        torch.manual_seed(2)
        H = torch.randn(64, 16) * 0.1
        H[:, 7] = 50.0  # Massive outlier channel
        W_down = torch.randn(8, 16)
        spec = analyze_layer_spectrum(H, W_down, top_n_outliers=3)
        self.assertEqual(spec["top_outliers"][0]["channel"], 7)
        self.assertGreater(spec["top1_trace_share_pct"], 99.0)


if __name__ == "__main__":
    unittest.main()
