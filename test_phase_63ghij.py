"""Regression coverage for NEXORA phases 6.3G through 6.3J."""

import unittest
from unittest.mock import patch

import numpy as np

import config
from enhancement_engine import (
    _MODE_FUNCTIONS,
    _professional_color_detail,
)
from ml_engine import (
    _build_face_protection_mask,
    _resolve_output_size,
    ml_upscale_detailed,
)


class ProfessionalFaceBoundarySafetyTests(unittest.TestCase):
    def setUp(self):
        self.source = np.zeros((64, 64, 3), dtype=np.uint8)

    def test_fully_outside_face_detection_is_ignored(self):
        mask, count = _build_face_protection_mask(
            self.source,
            detections=[((90, 90, 20, 20), None)],
        )
        self.assertIsNone(mask)
        self.assertEqual(count, 0)

    def test_partially_outside_face_detection_is_clipped(self):
        mask, count = _build_face_protection_mask(
            self.source,
            detections=[((-8, 12, 24, 28), None)],
        )
        self.assertEqual(count, 1)
        self.assertEqual(mask.shape, self.source.shape[:2])
        self.assertGreater(int(mask[24, 5]), 0)


class ProfessionalNaturalDetailTests(unittest.TestCase):
    def test_clean_image_skips_unneeded_clahe(self):
        image = np.full((32, 40, 3), 128, dtype=np.uint8)
        with patch("enhancement_engine._clahe", side_effect=AssertionError("CLAHE should be skipped")):
            result = _professional_color_detail(
                image.copy(),
                {"low_contrast": False, "portrait": False, "noisy": False, "dull": False},
                0.8,
            )
        self.assertEqual(result.shape, image.shape)
        self.assertEqual(result.dtype, np.uint8)

    def test_low_contrast_portrait_uses_restrained_local_contrast(self):
        image = np.full((32, 40, 3), 128, dtype=np.uint8)
        with patch("enhancement_engine._clahe", side_effect=lambda arr, clip, grid: arr.copy()) as clahe:
            result = _professional_color_detail(
                image.copy(),
                {"low_contrast": True, "portrait": True, "noisy": True, "dull": False},
                0.8,
            )
        self.assertEqual(result.shape, image.shape)
        self.assertLessEqual(clahe.call_args.kwargs["clip"], 0.30)


class OutputAndMemoryRegressionTests(unittest.TestCase):
    def test_two_x_and_four_x_output_sizes_preserve_aspect_ratio(self):
        two_x, two_scale, two_capped = _resolve_output_size(1200, 800, 2.0, max_side=3840)
        four_x, four_scale, four_capped = _resolve_output_size(1200, 800, 4.0, max_side=3840)

        self.assertEqual(two_x, (2400, 1600))
        self.assertEqual(four_x, (3840, 2560))
        self.assertAlmostEqual(two_scale, 2.0)
        self.assertAlmostEqual(four_scale, 3.2)
        self.assertFalse(two_capped)
        self.assertTrue(four_capped)

    def test_ai_metadata_reports_bounded_image_buffer_estimate(self):
        source = np.full((8, 10, 3), 80, dtype=np.uint8)
        restored = np.full_like(source, 120)

        with patch("ml_engine._get_session", return_value=object()), patch(
            "ml_engine._run_tiled", return_value=restored.copy()
        ), patch(
            "ml_engine._build_face_protection_mask", return_value=(None, 0)
        ):
            output, metadata = ml_upscale_detailed(source, scale=1.0)

        self.assertEqual(output.shape, source.shape)
        self.assertEqual(metadata["output_bytes"], output.nbytes)
        self.assertGreaterEqual(
            metadata["image_buffer_bytes_estimate"], metadata["output_bytes"]
        )
        self.assertIn("excludes ONNX model weights", metadata["memory_estimate_note"])

    def test_all_configured_modes_have_processing_implementations(self):
        for mode in config.MODES:
            with self.subTest(mode=mode):
                self.assertTrue(
                    mode == config.SMART_MODE or mode in _MODE_FUNCTIONS,
                    f"No processing dispatch is registered for {mode!r}",
                )


if __name__ == "__main__":
    unittest.main()
