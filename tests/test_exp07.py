"""Unit tests for V2 dataset disjointness and Exp-07 streaming O(1) Gram solvers."""

from __future__ import annotations

import unittest

from scripts.remote.prepare_v2_datasets import (
    CEVAL_CAL_VAL_SUBJECTS,
    CEVAL_HELDOUT_SUBJECTS,
    MMLU_CAL_VAL_SUBJECTS,
    MMLU_HELDOUT_SUBJECTS,
    verify_disjoint_subjects,
)
from src.analysis.exp06_midlayer import whitened_asvd_weight
from src.analysis.exp07_fullrank import (
    coupled_rrr_from_gram,
    solve_ridge_from_gram,
    whitened_asvd_from_gram,
)

try:
    import torch
except ImportError:
    torch = None


class TestV2Splits(unittest.TestCase):
    def test_disjoint_subjects(self) -> None:
        verify_disjoint_subjects()
        self.assertEqual(set(MMLU_CAL_VAL_SUBJECTS).intersection(MMLU_HELDOUT_SUBJECTS), set())
        self.assertEqual(set(CEVAL_CAL_VAL_SUBJECTS).intersection(CEVAL_HELDOUT_SUBJECTS), set())
        self.assertGreaterEqual(len(MMLU_HELDOUT_SUBJECTS), 5)


@unittest.skipIf(torch is None, "requires torch")
class TestExp07StreamingMath(unittest.TestCase):
    def test_streaming_ridge_matches_dense_ridge(self) -> None:
        from src.analysis.shallow_ablation_eval import solve_ridge_down_proj

        torch.manual_seed(10)
        T, d_ff, d_model = 96, 24, 12
        H = torch.randn(T, d_ff)
        W_orig = torch.randn(d_model, d_ff)
        Y = H @ W_orig.T + 0.05 * torch.randn(T, d_model)
        keep = [0, 2, 5, 7, 9, 11, 14, 18, 21]

        W_dense, lam_dense = solve_ridge_down_proj(H[:, keep], Y, W_orig[:, keep], ridge_lambda=0.02, return_lambda=True)
        G_H = H.T @ H
        C_HY = H.T @ Y
        W_gram, lam_gram = solve_ridge_from_gram(G_H, C_HY, W_orig, keep, ridge_lambda=0.02)

        self.assertAlmostEqual(lam_dense, lam_gram, places=6)
        self.assertLess((W_dense - W_gram).abs().max().item(), 1e-4)

    def test_streaming_asvd_matches_dense_asvd(self) -> None:
        torch.manual_seed(11)
        X = torch.randn(128, 16) * torch.tensor([5.0] * 4 + [0.2] * 12)
        W = torch.randn(8, 16)
        W_dense = whitened_asvd_weight(W, X, rank=4, damp=1e-4)
        W_gram = whitened_asvd_from_gram(W, X.T @ X, X.shape[0], rank=4, damp=1e-4)
        self.assertLess((W_dense - W_gram).abs().max().item(), 1e-4)

    def test_coupled_rrr_beats_uncoupled_on_perturbed_input(self) -> None:
        torch.manual_seed(12)
        T, d_ff, d_model = 256, 20, 10
        H_orig = torch.randn(T, d_ff)
        W_down = torch.randn(d_model, d_ff)
        Y_orig = H_orig @ W_down.T
        # Perturb H_orig systematically (simulating compressed gate/up scaling & rotation)
        rot = torch.eye(d_ff) * 0.8 + 0.1 * torch.randn(d_ff, d_ff)
        H_tilde = H_orig @ rot

        W_uncoupled = whitened_asvd_from_gram(W_down, H_orig.T @ H_orig, T, rank=6, damp=1e-4)
        W_coupled = coupled_rrr_from_gram(H_tilde.T @ H_tilde, H_tilde.T @ Y_orig, T, rank=6, damp=1e-4)

        err_uncoupled = (Y_orig - H_tilde @ W_uncoupled.T).norm().item()
        err_coupled = (Y_orig - H_tilde @ W_coupled.T).norm().item()
        self.assertLess(err_coupled, err_uncoupled * 0.8)


if __name__ == "__main__":
    unittest.main()
