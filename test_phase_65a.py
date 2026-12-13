"""Regression tests for Phase 6.5A Professional Enhancement optimization."""

import unittest
from unittest.mock import patch

import numpy as np

from ml_engine import _adaptive_tile_size, ml_upscale_detailed


class ProfessionalAdaptiveTileTests(unittest.TestCase):
    def test_professional_tile_size_uses_available_memory(self):
        image = np.zeros((4000, 3000, 3), dtype=np.uint8)
        self.assertEqual(
            _adaptive_tile_size(image, 192, professional=True, available_memory_mb=900),
            64,
        )
        self.assertEqual(
            _adaptive_tile_size(image, 192, professional=True, available_memory_mb=2200),
            96,
        )
        self.assertEqual(
            _adaptive_tile_size(image, 192, professional=True, available_memory_mb=5000),
            128,
        )

    def test_professional_tile_size_is_conservative_when_memory_is_unknown(self):
        image = np.zeros((4000, 3000, 3), dtype=np.uint8)
        with patch("ml_engine._available_memory_mb", return_value=None):
            self.assertEqual(
                _adaptive_tile_size(image, 192, professional=True),
                96,
            )

    def test_non_professional_tile_policy_remains_unchanged(self):
        image = np.zeros((4000, 3000, 3), dtype=np.uint8)
        self.assertEqual(_adaptive_tile_size(image, 192), 96)

    def test_professional_optimization_is_forwarded_to_tiled_inference(self):
        source = np.full((8, 8, 3), 80, dtype=np.uint8)
        restored = np.full_like(source, 120)
        with patch("ml_engine._get_session", return_value=object()), patch(
            "ml_engine._run_tiled", return_value=restored.copy()
        ) as run_tiled, patch(
            "ml_engine._build_face_protection_mask", return_value=(None, 0)
        ), patch(
            "ml_engine._adaptive_ai_blend_strength", return_value=0.80
        ):
            output, metadata = ml_upscale_detailed(
                source,
                scale=1.0,
                model_name="Best quality (very slow)",
                professional_optimization=True,
                face_protection_blend=0.38,
            )

        self.assertEqual(output.shape, source.shape)
        self.assertTrue(metadata["professional_optimization"])
        self.assertIn("selected_tile_size", metadata)
        self.assertTrue(run_tiled.call_args.kwargs["professional_optimization"])


if __name__ == "__main__":
    unittest.main()
