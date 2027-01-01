"""Unit tests for Exp-09A sequential calibration and physical heterogeneous FFN export."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.compression.hetero_export import compute_ffn_param_stats

try:
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM
except ImportError:  # pragma: no cover
    torch = None
    Qwen2Config = None
    Qwen2ForCausalLM = None


class TestHeteroExportMath(unittest.TestCase):
    def test_param_stats_calculation(self) -> None:
        stats = compute_ffn_param_stats(
            num_layers=4,
            d_model=16,
            orig_d_ff=32,
            per_layer_d_ff={0: 32, 1: 16, 2: 16, 3: 32},
        )
        self.assertEqual(stats["orig_ffn_params"], 4 * 3 * 16 * 32)
        self.assertEqual(stats["exported_ffn_params"], 2 * 3 * 16 * 32 + 2 * 3 * 16 * 16)
        self.assertAlmostEqual(stats["ffn_reduction_pct"], 25.0, places=4)


@unittest.skipIf(torch is None or Qwen2ForCausalLM is None, "PyTorch + transformers required")
class TestExp09EndToEnd(unittest.TestCase):
    def _make_tiny_qwen2(self, tie_word_embeddings: bool = True):
        torch.manual_seed(42)
        cfg = Qwen2Config(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            tie_word_embeddings=tie_word_embeddings,
        )
        model = Qwen2ForCausalLM(cfg)
        model.eval()
        return model

    def test_layer_stepping_matches_full_forward(self) -> None:
        import inspect
        from src.analysis.exp09_seq_export import _call_decoder_layer

        model = self._make_tiny_qwen2()
        ids = torch.randint(0, 128, (1, 12))
        supports_pos_emb = "position_embeddings" in inspect.signature(model.model.layers[0].forward).parameters

        with torch.no_grad():
            full_h = model.model(input_ids=ids, use_cache=False).last_hidden_state
            h = model.model.embed_tokens(ids)
            for layer in model.model.layers:
                h = _call_decoder_layer(model, layer, h, supports_pos_emb)
            h = model.model.norm(h)

        self.assertLess(float((full_h - h).abs().max().item()), 1e-5)

    def test_sequential_calibration_and_physical_export_exact_equivalence(self) -> None:
        from src.analysis.exp06_midlayer import restore_mlp_weights
        from src.analysis.exp09_seq_export import compute_clean_rms_ranks, sequential_calibrate_schedule
        from src.compression.hetero_export import apply_hetero_ffn_slice, load_hetero_qwen2, save_hetero_qwen2

        model = self._make_tiny_qwen2(tie_word_embeddings=True)
        cal_batches = [torch.randint(0, 128, (1, 16)) for _ in range(4)]
        probe_ids = torch.randint(0, 128, (1, 10))
        schedule = {0: 0.0, 1: 50.0, 2: 25.0, 3: 0.0}

        rms_ranks = compute_clean_rms_ranks(model, cal_batches, chunk_size=2)

        for mode in ("seq_ffn", "seq_block"):
            with restore_mlp_weights(model.model.layers, [1, 2]):
                cal_weights = sequential_calibrate_schedule(
                    model, cal_batches, schedule, rms_ranks, mode=mode, ridge_lambda=0.1
                )
                with torch.no_grad():
                    masked_logits = model(input_ids=probe_ids, use_cache=False).logits.clone()

                if mode == "seq_block":
                    # Physically slice a copy, save, reload, and verify exact logit match
                    import copy

                    m_slice = copy.deepcopy(model)
                    # Note: restore clean unmasked weights? Not needed since keep columns hold calibrated values
                    keep_map = {l: keep for l, (keep, _w) in cal_weights.items()}
                    down_map = {l: w for l, (_keep, w) in cal_weights.items()}
                    stats = apply_hetero_ffn_slice(m_slice, keep_map, calibrated_down_by_layer=down_map)
                    self.assertEqual(m_slice.model.layers[1].mlp.down_proj.in_features, 32)
                    self.assertEqual(m_slice.model.layers[2].mlp.down_proj.in_features, 48)

                    with tempfile.TemporaryDirectory() as tmpdir:
                        manifest = save_hetero_qwen2(
                            m_slice,
                            None,
                            Path(tmpdir),
                            per_layer_intermediate_size=stats["per_layer_intermediate_size"],
                            schedule={str(k): v for k, v in schedule.items()},
                            keep_indices_by_layer=keep_map,
                        )
                        self.assertTrue(manifest["tied_lm_head"])
                        reloaded = load_hetero_qwen2(Path(tmpdir), device="cpu")
                        with torch.no_grad():
                            reloaded_logits = reloaded(input_ids=probe_ids, use_cache=False).logits
                        max_diff = float((masked_logits - reloaded_logits).abs().max().item())
                        self.assertLess(max_diff, 1e-5)


if __name__ == "__main__":
    unittest.main()
