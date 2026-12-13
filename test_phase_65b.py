"""Regression tests for Phase 6.5B Professional AI diagnostics."""

import unittest
from unittest.mock import patch

import numpy as np

from ml_engine import _run_tiled, ml_upscale_detailed


class ProfessionalAIDiagnosticsTests(unittest.TestCase):
    def test_tiled_inference_records_actual_tile_count_and_duration(self):
        source = np.zeros((70, 70, 3), dtype=np.uint8)
        predicted = np.full((280, 280, 3), 90, dtype=np.uint8)
        diagnostics = {}

        with patch("ml_engine._run_tile", return_value=predicted):
            output = _run_tiled(
                object(),
                source,
                tile=256,
                pad=0,
                output_size=(70, 70),
                professional_optimization=True,
                diagnostics=diagnostics,
                available_memory_mb=5000,
            )

        self.assertEqual(output.shape, source.shape)
        self.assertEqual(diagnostics["selected_tile_size"], 128)
        self.assertEqual(diagnostics["tile_count"], 1)
        self.assertGreaterEqual(diagnostics["tile_inference_seconds"], 0.0)
        self.assertEqual(diagnostics["available_memory_mb"], 5000)

    def test_professional_upscale_exposes_model_and_tile_diagnostics(self):
        source = np.full((8, 8, 3), 80, dtype=np.uint8)
        restored = np.full_like(source, 120)

        def fake_tiled(*args, diagnostics=None, **kwargs):
            diagnostics.update({
                "selected_tile_size": 96,
                "tile_count": 3,
                "tile_inference_seconds": 1.25,
                "available_memory_mb": 1800,
            })
            return restored.copy()

        with patch("ml_engine._get_session", return_value=object()), patch(
            "ml_engine._run_tiled", side_effect=fake_tiled
        ), patch(
            "ml_engine._available_memory_mb", return_value=1800
        ), patch(
            "ml_engine._build_face_protection_mask", return_value=(None, 0)
        ), patch(
            "ml_engine._adaptive_ai_blend_strength", return_value=0.80
        ):
            output, metadata = ml_upscale_detailed(
                source,
                scale=1.0,
                model_name="Fast (recommended for laptops)",
                professional_optimization=True,
                face_protection_blend=0.38,
            )

        self.assertEqual(output.shape, source.shape)
        self.assertEqual(metadata["selected_tile_size"], 96)
        self.assertEqual(metadata["tile_count"], 3)
        self.assertEqual(metadata["tile_inference_seconds"], 1.25)
        self.assertEqual(metadata["professional_available_memory_mb"], 1800)
        self.assertIsNotNone(metadata["model_load_seconds"])
        self.assertEqual(metadata["ort_intra_op_threads"], 2)


if __name__ == "__main__":
    unittest.main()
