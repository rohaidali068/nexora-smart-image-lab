"""Regression tests for Pro Studio restoration-mode sharpening."""
import unittest

import numpy as np

from enhancement_engine import _mode_hd, _mode_pro_ai, _mode_ultra_hd


class ProStudioRestorationTests(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[0:96, 0:128]
        base = np.clip(70 + x * 0.65 + y * 0.22, 0, 255).astype(np.uint8)
        self.image = np.dstack((base, base, base))
        self.image[:, 60:64] = 220
        self.info = {
            "blur_need": 0.72,
            "noise": 2.0,
            "noisy": False,
            "portrait": False,
            "dark": False,
            "cast": False,
        }

    def _assert_valid_result(self, result):
        self.assertEqual(result.shape, self.image.shape)
        self.assertEqual(result.dtype, np.uint8)
        self.assertTrue(np.isfinite(result).all())

    def test_hd_enhancement_runs(self):
        self._assert_valid_result(_mode_hd(self.image.copy(), 0.7, self.info))

    def test_ultra_hd_fallback_runs(self):
        self._assert_valid_result(
            _mode_ultra_hd(self.image.copy(), 0.7, self.info, ai_will_run=False)
        )

    def test_professional_ai_fallback_runs(self):
        self._assert_valid_result(
            _mode_pro_ai(self.image.copy(), 0.7, self.info, ai_will_run=False)
        )


if __name__ == "__main__":
    unittest.main()
