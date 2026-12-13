"""Model-free tests for NEXORA's image quality analysis plan."""

import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from enhancement_engine import _build_quality_profile, analyze_image


class QualityProfileTests(unittest.TestCase):
    def test_clean_image_gets_light_plan_without_ai(self):
        profile = _build_quality_profile({})
        self.assertEqual(profile["processing_level"], "Light")
        self.assertFalse(profile["needs_ai"])
        self.assertFalse(profile["needs_denoise"])
        self.assertFalse(profile["needs_upscale"])
        self.assertTrue(profile["avoid_overprocessing"])
        self.assertEqual(
            profile["operations"],
            ["No major correction needed; use light enhancement only"],
        )

    def test_blur_noise_and_low_resolution_select_only_relevant_actions(self):
        profile = _build_quality_profile({
            "blurry": True,
            "noisy": True,
            "low_res": True,
        })
        self.assertTrue(profile["needs_ai"])
        self.assertTrue(profile["needs_denoise"])
        self.assertTrue(profile["needs_upscale"])
        self.assertIn("Restore fine detail", profile["operations"])
        self.assertIn("Reduce image noise", profile["operations"])
        self.assertIn("Upscale for larger viewing", profile["operations"])
        self.assertFalse(profile["avoid_overprocessing"])

    def test_lighting_and_colour_issues_do_not_trigger_ai_by_themselves(self):
        profile = _build_quality_profile({
            "dark": True,
            "dull": True,
        })
        self.assertFalse(profile["needs_ai"])
        self.assertTrue(profile["needs_tone"])
        self.assertTrue(profile["needs_color"])
        self.assertEqual(profile["processing_level"], "Balanced")

    def test_severe_blur_or_compression_selects_intensive_plan(self):
        profile = _build_quality_profile({
            "very_blurry": True,
            "blurry": True,
        })
        self.assertEqual(profile["processing_level"], "Intensive")
        self.assertTrue(profile["needs_ai"])

    def test_portrait_plan_mentions_conservative_face_protection(self):
        profile = _build_quality_profile({"portrait": True})
        self.assertIn(
            "Use conservative face-detail protection",
            profile["operations"],
        )
        self.assertFalse(profile["needs_ai"])

    def test_image_analysis_returns_integrated_quality_profile(self):
        image = Image.fromarray(
            np.full((64, 64, 3), 128, dtype=np.uint8),
            mode="RGB",
        )
        with patch("enhancement_engine._noise_sigma", return_value=1.0), patch(
            "enhancement_engine._compression_artifacts", return_value=1.0
        ), patch("enhancement_engine._detect_faces", return_value=[]), patch(
            "enhancement_engine._skin_mask",
            return_value=np.zeros((64, 64), dtype=np.float32),
        ):
            info = analyze_image(image)

        self.assertIn("quality_profile", info)
        self.assertTrue(info["quality_profile"]["needs_ai"])
        self.assertTrue(info["quality_profile"]["needs_upscale"])


if __name__ == "__main__":
    unittest.main()
