"""Fast, model-free regression tests for NEXORA's source-aware AI blend.

Run with:
    python -m unittest test_quality_safety.py
These tests do not download models or claim to verify facial identity.
"""
import unittest

import numpy as np

from ml_engine import AI_BLEND, _blend_ai_with_source


class SourceAwareBlendTests(unittest.TestCase):
    def setUp(self):
        self.ai = np.full((8, 8, 3), 200, dtype=np.uint8)
        self.source = np.full((8, 8, 3), 100, dtype=np.uint8)

    def test_default_blend_retains_ten_percent_source(self):
        self.assertAlmostEqual(AI_BLEND, 0.90)
        result = _blend_ai_with_source(self.ai, self.source)
        self.assertTrue(np.all(result == 190))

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


if __name__ == "__main__":
    unittest.main()
