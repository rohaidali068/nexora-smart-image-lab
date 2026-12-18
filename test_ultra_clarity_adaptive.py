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

    def test_missing_quality_metadata_uses_safe_defaults(self):
        values = _ultra_clarity_detail_profile({}, 0.75)
        self.assertEqual(len(values), 3)
        self.assertTrue(all(value >= 0.0 for value in values))


if __name__ == "__main__":
    unittest.main()
