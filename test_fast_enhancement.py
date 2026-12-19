"""Regression tests for the lightweight Fast Enhancement path."""
import unittest
from unittest import mock

import numpy as np

from enhancement_engine import _fast_detail_finish, _mode_fast


class FastEnhancementTests(unittest.TestCase):
    def _sample(self):
        y, x = np.mgrid[0:96, 0:128]
        base = np.clip(65 + x * 0.75 + y * 0.25, 0, 255).astype(np.uint8)
        image = np.dstack((base, base, base))
        image[:, 62:66] = 220
        return image

    def test_fast_detail_finish_preserves_shape_and_dtype(self):
        image = self._sample()
        result = _fast_detail_finish(
            image, {"blur_need": 0.8, "noise": 3.0}, 0.7
        )
        self.assertEqual(result.shape, image.shape)
        self.assertEqual(result.dtype, np.uint8)

    def test_noisy_portrait_gets_more_conservative_detail(self):
        image = self._sample()
        info = {"blur_need": 0.8, "noise": 8.0}
        normal = _fast_detail_finish(image, info, 0.75)
        portrait = _fast_detail_finish(
            image, {**info, "portrait": True, "noisy": True}, 0.75
        )
        normal_change = np.mean(np.abs(normal.astype(np.int16) - image.astype(np.int16)))
        portrait_change = np.mean(np.abs(portrait.astype(np.int16) - image.astype(np.int16)))
        self.assertLess(portrait_change, normal_change)

    def test_fast_mode_does_not_call_heavy_denoising_or_face_detection(self):
        image = self._sample()
        info = {
            "blur_need": 0.6, "noise": 2.0, "brightness": 125.0,
            "low_contrast": False, "dark": False, "bright": False,
            "blown": False, "cast": False, "dull": False,
            "portrait": False, "noisy": False,
        }
        with mock.patch("enhancement_engine._denoise", side_effect=AssertionError("NLM called")), \
             mock.patch("enhancement_engine._detect_faces", side_effect=AssertionError("face detector called")):
            result = _mode_fast(image, 0.7, info)
        self.assertEqual(result.shape, image.shape)
        self.assertEqual(result.dtype, np.uint8)


if __name__ == "__main__":
    unittest.main()
