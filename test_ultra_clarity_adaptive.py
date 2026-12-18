"""Regression tests for Ultra Clarity's adaptive detail profile."""
import unittest

from enhancement_engine import _ultra_clarity_detail_profile


class UltraClarityAdaptiveDetailTests(unittest.TestCase):
    def test_stronger_blur_gets_more_detail_recovery(self):
        soft = _ultra_clarity_detail_profile({"blur_need": 0.15}, 0.75)
        blurry = _ultra_clarity_detail_profile({"blur_need": 0.95}, 0.75)
        self.assertGreater(blurry[0], soft[0])
        self.assertGreater(blurry[1], soft[1])
        self.assertGreater(blurry[2], soft[2])

    def test_noisy_portrait_uses_more_conservative_detail(self):
        normal = _ultra_clarity_detail_profile({"blur_need": 0.8}, 0.75)
        protected = _ultra_clarity_detail_profile(
            {"blur_need": 0.8, "noisy": True, "portrait": True}, 0.75
        )
        self.assertLess(protected[0], normal[0])
        self.assertLess(protected[1], normal[1])
        self.assertLess(protected[2], normal[2])

    def test_profile_is_bounded_for_extreme_inputs(self):
        values = _ultra_clarity_detail_profile(
            {"blur_need": 99, "noisy": True, "portrait": True}, 99
        )
        self.assertTrue(all(0.0 <= value <= 1.0 for value in values))
        self.assertLessEqual(values[2], 0.32)


    def test_final_sharpening_preserves_lab_chroma_channels(self):
        import cv2
        import numpy as np
        from enhancement_engine import _ultra_luma_sharpen

        image = np.zeros((48, 64, 3), dtype=np.uint8)
        image[:, :32] = (30, 90, 170)
        image[:, 32:] = (180, 140, 60)
        before = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        after_image = _ultra_luma_sharpen(image, 0.22, 0.72)
        after = cv2.cvtColor(after_image, cv2.COLOR_BGR2LAB)
        np.testing.assert_allclose(after[:, :, 1:], before[:, :, 1:], atol=2)

    def test_final_sharpening_has_bounded_luminance_change(self):
        import cv2
        import numpy as np
        from enhancement_engine import _ultra_luma_sharpen

        rng = np.random.default_rng(7)
        image = rng.integers(40, 216, size=(64, 64, 3), dtype=np.uint8)
        before = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.int16)
        result = _ultra_luma_sharpen(image, 0.32, 0.72, noise_sigma=8.0)
        after = cv2.cvtColor(result, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.int16)
        self.assertLessEqual(int(np.max(np.abs(after - before))), 5)

    def test_zero_sharpening_returns_original_array(self):
        import numpy as np
        from enhancement_engine import _ultra_luma_sharpen

        image = np.full((12, 12, 3), 127, dtype=np.uint8)
        self.assertIs(_ultra_luma_sharpen(image, 0.0), image)

    def test_missing_quality_metadata_uses_safe_defaults(self):
        values = _ultra_clarity_detail_profile({}, 0.75)
        self.assertEqual(len(values), 3)
        self.assertTrue(all(value >= 0.0 for value in values))


if __name__ == "__main__":
    unittest.main()
