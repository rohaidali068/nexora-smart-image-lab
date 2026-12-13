"""Regression tests for bounded high-resolution Real-ESRGAN output sizing."""

import unittest
from unittest.mock import patch

import numpy as np

from ml_engine import _resolve_output_size, ml_upscale_detailed


class HighResolutionOutputTests(unittest.TestCase):
    def test_two_x_output_preserves_aspect_ratio(self):
        size, effective, capped = _resolve_output_size(1600, 900, 2.0, max_side=3840)
        self.assertEqual(size, (3200, 1800))
        self.assertEqual(effective, 2.0)
        self.assertFalse(capped)

    def test_four_x_output_is_capped_without_changing_aspect_ratio(self):
        size, effective, capped = _resolve_output_size(1600, 900, 4.0, max_side=3840)
        self.assertEqual(size, (3840, 2160))
        self.assertAlmostEqual(effective, 2.4)
        self.assertTrue(capped)

    def test_invalid_scale_and_dimensions_are_rejected(self):
        with self.assertRaises(ValueError):
            _resolve_output_size(0, 900, 2.0)
        with self.assertRaises(ValueError):
            _resolve_output_size(1600, 900, 0)

    def test_ai_metadata_reports_actual_output_and_memory(self):
        source = np.full((8, 12, 3), 70, dtype=np.uint8)
        restored = np.full((16, 24, 3), 130, dtype=np.uint8)

        with patch("ml_engine.config.MAX_OUTPUT_SIDE", 3840), patch(
            "ml_engine._get_session", return_value=object()
        ), patch(
            "ml_engine._run_tiled", return_value=restored.copy()
        ), patch(
            "ml_engine._build_face_protection_mask", return_value=(None, 0)
        ), patch(
            "ml_engine._adaptive_ai_blend_strength", return_value=0.80
        ):
            output, metadata = ml_upscale_detailed(source, scale=2.0)

        self.assertEqual(output.shape, (16, 24, 3))
        self.assertEqual(metadata["orig_size"], (12, 8))
        self.assertEqual(metadata["output_size"], (24, 16))
        self.assertEqual(metadata["effective_scale"], 2.0)
        self.assertFalse(metadata["output_capped"])
        self.assertAlmostEqual(metadata["output_megapixels"], 0.0004)
        self.assertEqual(metadata["output_bytes"], output.nbytes)


if __name__ == "__main__":
    unittest.main()
