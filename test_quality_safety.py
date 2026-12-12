"""Fast, model-free regression tests for NEXORA's source-aware AI blend.

Run with:
    python -m unittest test_quality_safety.py
These tests do not download models or claim to verify facial identity.
"""
import unittest

import numpy as np

from ml_engine import (
    AI_BLEND,
    AI_BLEND_MIN,
    AI_BLEND_MAX,
    _adaptive_ai_blend_strength,
    _blend_ai_with_source,
    ml_upscale_detailed,
)

from unittest.mock import patch


class SourceAwareBlendTests(unittest.TestCase):
    def setUp(self):
        self.ai = np.full((8, 8, 3), 200, dtype=np.uint8)
        self.source = np.full((8, 8, 3), 100, dtype=np.uint8)

    def test_default_blend_retains_ten_percent_source(self):
        self.assertAlmostEqual(AI_BLEND, 0.90)
        result = _blend_ai_with_source(self.ai, self.source)
        self.assertTrue(np.all(result == 190))

    def test_adaptive_blend_stays_within_safe_bounds(self):
        sharp = np.indices((64, 64)).sum(axis=0) % 2
        sharp = np.repeat((sharp * 255).astype(np.uint8)[:, :, None], 3, axis=2)
        soft = np.full((64, 64, 3), 128, dtype=np.uint8)

        sharp_weight = _adaptive_ai_blend_strength(sharp)
        soft_weight = _adaptive_ai_blend_strength(soft)

        self.assertGreaterEqual(sharp_weight, AI_BLEND_MIN)
        self.assertLessEqual(sharp_weight, AI_BLEND_MAX)
        self.assertGreaterEqual(soft_weight, AI_BLEND_MIN)
        self.assertLessEqual(soft_weight, AI_BLEND_MAX)
        self.assertLess(sharp_weight, soft_weight)

    def test_adaptive_blend_rejects_invalid_source(self):
        with self.assertRaises(ValueError):
            _adaptive_ai_blend_strength(np.zeros((8, 8), dtype=np.uint8))

    def test_adaptive_blend_handles_tiny_source(self):
        tiny = np.zeros((2, 2, 3), dtype=np.uint8)
        self.assertEqual(_adaptive_ai_blend_strength(tiny), AI_BLEND_MAX)

    def test_zero_ai_weight_returns_source(self):
        result = _blend_ai_with_source(self.ai, self.source, blend=0.0)
        np.testing.assert_array_equal(result, self.source)

    def test_full_ai_weight_returns_ai(self):
        result = _blend_ai_with_source(self.ai, self.source, blend=1.0)
        np.testing.assert_array_equal(result, self.ai)

    def test_mismatched_shapes_are_rejected(self):
        with self.assertRaises(ValueError):
            _blend_ai_with_source(self.ai, self.source[:4])

    def test_non_uint8_input_is_rejected(self):
        with self.assertRaises(ValueError):
            _blend_ai_with_source(self.ai.astype(np.float32), self.source)

    def test_non_finite_weight_is_rejected(self):
        with self.assertRaises(ValueError):
            _blend_ai_with_source(self.ai, self.source, blend=float("nan"))


class RestorationCleanupRegressionTests(unittest.TestCase):
    def test_detailed_upscale_releases_restored_canvas_only_once(self):
        # Model-free regression: mocked inference returns a 4x canvas.
        source = np.full((8, 8, 3), 80, dtype=np.uint8)
        restored = np.full((32, 32, 3), 120, dtype=np.uint8)

        with patch("ml_engine._get_session", return_value=object()), patch(
            "ml_engine._run_tiled", return_value=restored.copy()
        ):
            output, metadata = ml_upscale_detailed(source, scale=1.0)

        self.assertEqual(output.shape, source.shape)
        self.assertEqual(metadata["output_size"], (8, 8))
        self.assertIn("ai_blend", metadata)


if __name__ == "__main__":
    unittest.main()
