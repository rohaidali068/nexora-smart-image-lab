"""Regression tests for same-resolution Professional Enhancement evaluation."""

import unittest

import numpy as np
from PIL import Image

from enhancement_engine import compare_image_quality


class ProfessionalQualityEvaluationTests(unittest.TestCase):
    def test_comparison_uses_original_dimensions_for_upscaled_output(self):
        rng = np.random.default_rng(6305)
        original = Image.fromarray(
            rng.integers(0, 256, size=(32, 48, 3), dtype=np.uint8),
            mode="RGB",
        )
        enhanced = original.resize((96, 64), Image.Resampling.LANCZOS)

        result = compare_image_quality(original, enhanced)

        self.assertEqual(result["comparison_size"], (48, 32))
        self.assertTrue(result["enhanced_resized_for_comparison"])
        self.assertEqual(set(result["before"]), {"sharpness", "noise", "edge_detail"})
        self.assertEqual(set(result["after"]), {"sharpness", "noise", "edge_detail"})
        self.assertEqual(set(result["delta"]), {"sharpness", "noise", "edge_detail"})
        self.assertEqual(len(result["signals"]), 3)
        self.assertTrue(result["assessment"])
        self.assertIn("oversharpening", result["note"])
        self.assertTrue(np.isfinite(list(result["after"].values())).all())

    def test_same_size_images_are_not_resized(self):
        image = Image.fromarray(
            np.full((40, 52, 3), 120, dtype=np.uint8),
            mode="RGB",
        )

        result = compare_image_quality(image, image.copy())

        self.assertEqual(result["comparison_size"], (52, 40))
        self.assertFalse(result["enhanced_resized_for_comparison"])
        self.assertEqual(result["delta"]["sharpness"], 0.0)
        self.assertEqual(result["delta"]["noise"], 0.0)
        self.assertEqual(result["delta"]["edge_detail"], 0.0)
        self.assertEqual(
            result["assessment"],
            "No substantial change was detected in these indicators.",
        )

    def test_noise_reduction_is_interpreted_as_improvement(self):
        image = Image.fromarray(
            np.full((40, 52, 3), 120, dtype=np.uint8),
            mode="RGB",
        )
        from unittest.mock import patch

        with patch("enhancement_engine._noise_sigma", side_effect=[5.0, 1.0]):
            result = compare_image_quality(image, image.copy())

        self.assertIn("Noise estimate: improved", result["signals"])
        self.assertEqual(result["assessment"], "Measured indicators improved overall.")

    def test_noise_increase_is_flagged_as_a_risk(self):
        image = Image.fromarray(
            np.full((40, 52, 3), 120, dtype=np.uint8),
            mode="RGB",
        )
        from unittest.mock import patch

        with patch("enhancement_engine._noise_sigma", side_effect=[1.0, 5.0]):
            result = compare_image_quality(image, image.copy())

        self.assertIn("Noise estimate: increased risk / declined", result["signals"])
        self.assertIn("declined", result["assessment"])

    def test_quality_comparison_does_not_modify_input_arrays(self):
        before = np.full((24, 30, 3), 80, dtype=np.uint8)
        after = np.full((48, 60, 3), 160, dtype=np.uint8)
        before_copy, after_copy = before.copy(), after.copy()

        compare_image_quality(before, after)

        np.testing.assert_array_equal(before, before_copy)
        np.testing.assert_array_equal(after, after_copy)

    def test_invalid_image_input_is_rejected(self):
        with self.assertRaises(ValueError):
            compare_image_quality(
                np.zeros((10, 10), dtype=np.uint8),
                np.zeros((10, 10, 3), dtype=np.uint8),
            )


if __name__ == "__main__":
    unittest.main()
