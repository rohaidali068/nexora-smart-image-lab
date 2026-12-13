"""Model-free regression tests for NEXORA Professional Enhancement."""
import unittest

import numpy as np
from PIL import Image

import config
from enhancement_engine import (
    _MODE_FUNCTIONS,
    _mode_professional,
    _professional_color_detail,
    enhance_image,
)


class ProfessionalEnhancementTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20261213)
        self.image = rng.integers(25, 225, size=(48, 64, 3), dtype=np.uint8)
        self.info = {
            "blur_need": 0.35,
            "low_contrast": False,
            "dull": False,
            "dark": False,
            "cast": False,
        }

    def test_professional_mode_is_registered(self):
        self.assertIn(config.PROFESSIONAL_MODE, config.MODES)
        self.assertIs(_MODE_FUNCTIONS[config.PROFESSIONAL_MODE], _mode_professional)

    def test_professional_preparation_preserves_shape_and_dtype(self):
        prepared = _mode_professional(
            self.image.copy(), 0.82, self.info, ai_will_run=True
        )
        self.assertEqual(prepared.shape, self.image.shape)
        self.assertEqual(prepared.dtype, np.uint8)

    def test_professional_post_ai_finish_preserves_shape_and_dtype(self):
        source = self.image.copy()
        finished = _professional_color_detail(source, self.info, 0.82)
        self.assertEqual(finished.shape, source.shape)
        self.assertEqual(finished.dtype, np.uint8)
        np.testing.assert_array_equal(source, self.image)

    def test_professional_mode_uses_ai_upscaler_when_supplied(self):
        image = Image.fromarray(self.image, mode="RGB")
        calls = []

        def fake_upscaler(bgr, scale):
            calls.append(scale)
            return bgr.copy()

        output, report = enhance_image(
            image,
            mode=config.PROFESSIONAL_MODE,
            strength=82,
            scale=1.0,
            highlights=48,
            vividness=58,
            clarity=82,
            info=self.info,
            upscaler=fake_upscaler,
        )

        self.assertEqual(calls, [1.0])
        self.assertTrue(report["ai_used"])
        self.assertIsNone(report["ai_error"])
        self.assertEqual(output.size, image.size)


if __name__ == "__main__":
    unittest.main()
