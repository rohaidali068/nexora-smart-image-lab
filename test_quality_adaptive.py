"""Model-free tests for adaptive Professional Enhancement and face safety."""

import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

import config
from enhancement_engine import (
    _build_quality_profile,
    _professional_adaptive_strength,
    smart_ai_needed,
    ultra_should_deblur,
    _professional_color_detail,
    _restore_source_texture,
    analyze_image,
    enhance_image,
)
from ml_engine import ml_upscale_detailed


class ProfessionalAdaptiveProcessingTests(unittest.TestCase):

    def test_source_texture_recovery_preserves_full_frame_detail(self):
        y, x = np.indices((48, 64))
        source = np.stack(
            (
                120 + 35 * np.sin(x * 0.9),
                120 + 35 * np.sin(y * 0.8),
                120 + 30 * np.sin((x + y) * 0.7),
            ),
            axis=2,
        ).clip(0, 255).astype(np.uint8)
        softened = cv2.GaussianBlur(source, (0, 0), 1.4)
        recovered = _restore_source_texture(source, softened, strength=0.30)

        self.assertEqual(recovered.shape, source.shape)
        self.assertEqual(recovered.dtype, np.uint8)
        self.assertGreater(
            float(np.std(recovered.astype(np.float32) - softened.astype(np.float32))),
            0.5,
        )

    def test_source_texture_recovery_supports_upscaled_output(self):
        source = np.full((24, 32, 3), 128, dtype=np.uint8)
        source[8:16, 8:24] = 190
        enhanced = cv2.resize(source, (64, 48), interpolation=cv2.INTER_CUBIC)
        recovered = _restore_source_texture(source, enhanced, strength=0.20)

        self.assertEqual(recovered.shape, (48, 64, 3))
        self.assertEqual(recovered.dtype, np.uint8)

    def test_source_texture_recovery_zero_strength_is_noop(self):
        source = np.random.default_rng(4).integers(0, 256, (20, 24, 3), dtype=np.uint8)
        enhanced = source.copy()
        result = _restore_source_texture(source, enhanced, strength=0.0)
        np.testing.assert_array_equal(result, enhanced)

    def test_source_texture_noise_threshold_reduces_weak_grain(self):
        rng = np.random.default_rng(12)
        source = np.clip(
            128 + rng.normal(0, 3, (64, 64, 3)), 0, 255
        ).astype(np.uint8)
        enhanced = np.full_like(source, 128)
        unfiltered = _restore_source_texture(
            source, enhanced, strength=0.30, noise_sigma=0.0
        )
        noise_aware = _restore_source_texture(
            source, enhanced, strength=0.30, noise_sigma=12.0
        )
        unfiltered_delta = float(np.mean(np.abs(
            unfiltered.astype(np.int16) - enhanced.astype(np.int16)
        )))
        filtered_delta = float(np.mean(np.abs(
            noise_aware.astype(np.int16) - enhanced.astype(np.int16)
        )))
        self.assertLess(filtered_delta, unfiltered_delta)

    def test_smart_ai_gate_selects_only_real_detail_loss(self):
        self.assertTrue(smart_ai_needed({"sharp": 80, "blurry": True, "mp": 1.2}))
        self.assertTrue(smart_ai_needed({"sharp": 140, "blurry": True, "mp": 2.0}))
        self.assertTrue(smart_ai_needed({"sharp": 180, "low_res": True, "mp": 0.5}))
        self.assertTrue(smart_ai_needed({"sharp": 180, "compressed": True, "compression": 1.4}))
        self.assertFalse(smart_ai_needed({"sharp": 220, "mp": 3.0, "compressed": False}))

    def test_adaptive_smart_detail_increases_real_edge_definition(self):
        from enhancement_engine import _adaptive_smart_detail

        source = np.zeros((64, 96, 3), dtype=np.uint8)
        source[:, 32:64] = 150
        source[:, 64:] = 220
        softened = cv2.GaussianBlur(source, (0, 0), 1.8)
        info = {"blur_need": 0.8, "noise": 0.0, "portrait": False, "noisy": False}
        enhanced = _adaptive_smart_detail(softened, info, 0.62)

        before_edge = abs(float(softened[:, 31:33].mean()) - float(softened[:, 32:34].mean()))
        after_edge = abs(float(enhanced[:, 31:33].mean()) - float(enhanced[:, 32:34].mean()))
        self.assertGreater(after_edge, before_edge)

    def test_adaptive_smart_detail_does_not_amplify_flat_sensor_grain(self):
        from enhancement_engine import _adaptive_smart_detail

        rng = np.random.default_rng(2026)
        source = np.clip(128 + rng.normal(0, 3, (96, 96, 3)), 0, 255).astype(np.uint8)
        info = {"blur_need": 0.7, "noise": 9.0, "portrait": False, "noisy": True}
        enhanced = _adaptive_smart_detail(source, info, 0.62)

        before_std = float(np.std(source.astype(np.float32)))
        after_std = float(np.std(enhanced.astype(np.float32)))
        self.assertLessEqual(after_std, before_std + 0.15)

    def test_adaptive_smart_detail_uses_gentler_portrait_strength(self):
        from enhancement_engine import _adaptive_smart_detail

        y, x = np.indices((64, 64))
        source = np.stack((100 + 20 * np.sin(x), 110 + 18 * np.sin(y), 120 + 16 * np.sin(x + y)), axis=2)
        source = np.clip(source, 0, 255).astype(np.uint8)
        common = {"blur_need": 0.8, "noise": 0.0, "noisy": False}
        general = _adaptive_smart_detail(source, {**common, "portrait": False}, 0.62)
        portrait = _adaptive_smart_detail(source, {**common, "portrait": True}, 0.62)
        general_change = float(np.mean(np.abs(general.astype(np.int16) - source.astype(np.int16))))
        portrait_change = float(np.mean(np.abs(portrait.astype(np.int16) - source.astype(np.int16))))
        self.assertLess(portrait_change, general_change)

    def test_smart_clarity_finish_adds_bounded_detail_without_changing_size(self):
        from enhancement_engine import _smart_clarity_finish

        y, x = np.indices((72, 96))
        source = np.stack(
            (90 + x // 3, 100 + y // 3, 110 + (x + y) // 6),
            axis=2,
        ).clip(0, 255).astype(np.uint8)
        softened = cv2.GaussianBlur(source, (0, 0), 1.2)
        info = {"noise": 1.0, "portrait": False, "noisy": False}
        result = _smart_clarity_finish(softened, info, 0.62)

        self.assertEqual(result.shape, softened.shape)
        self.assertEqual(result.dtype, np.uint8)
        self.assertTrue(np.isfinite(result).all())
        self.assertGreater(
            float(np.mean(np.abs(result.astype(np.int16) - softened.astype(np.int16)))),
            0.05,
        )

    def test_smart_clarity_finish_is_gentler_on_portraits_and_noise(self):
        from enhancement_engine import _smart_clarity_finish

        rng = np.random.default_rng(2027)
        source = np.clip(120 + rng.normal(0, 5, (64, 64, 3)), 0, 255).astype(np.uint8)
        common = {"noise": 10.0, "noisy": True}
        portrait = _smart_clarity_finish(source, {**common, "portrait": True}, 0.62)
        general = _smart_clarity_finish(source, {**common, "portrait": False}, 0.62)

        self.assertEqual(portrait.shape, source.shape)
        self.assertEqual(general.shape, source.shape)
        self.assertLessEqual(
            float(np.std(portrait.astype(np.float32))),
            float(np.std(general.astype(np.float32))) + 0.5,
        )

    def test_smart_enhancement_refines_a_balanced_photo_without_loading_ai(self):
        y, x = np.indices((96, 128))
        pixels = np.stack(
            (
                70 + x // 3,
                85 + y // 3,
                105 + (x + y) // 6,
            ),
            axis=2,
        ).clip(0, 255).astype(np.uint8)
        source = Image.fromarray(pixels)
        info = analyze_image(source)

        enhanced, report = enhance_image(
            source,
            mode=config.SMART_MODE,
            strength=62,
            scale=1.0,
            info=info,
            upscaler=None,
        )

        self.assertFalse(report["ai_used"])
        self.assertEqual(enhanced.size, source.size)
        self.assertGreater(
            float(np.mean(np.abs(
                np.asarray(enhanced, dtype=np.int16)
                - np.asarray(source, dtype=np.int16)
            ))),
            0.05,
        )

    def test_clean_image_uses_reduced_processing_strength(self):
        strength = _professional_adaptive_strength(
            {"quality_profile": {"issues": []}}, 0.82
        )
        self.assertAlmostEqual(strength, 0.82 * 0.72, places=5)

    def test_detail_loss_preserves_full_recovery_strength(self):
        strength = _professional_adaptive_strength(
            {"blurry": True, "quality_profile": {"issues": ["blur"]}},
            0.82,
        )
        self.assertAlmostEqual(strength, 0.82, places=5)

    def test_noisy_portrait_uses_more_conservative_strength(self):
        strength = _professional_adaptive_strength(
            {
                "blurry": True,
                "noisy": True,
                "portrait": True,
                "quality_profile": {"issues": ["blur", "noise"]},
            },
            0.82,
        )
        self.assertLess(strength, 0.82)
        self.assertGreaterEqual(strength, 0.35)

    def test_clean_landscape_keeps_more_texture_than_clean_general_image(self):
        general = _professional_adaptive_strength(
            {"orientation": "square", "quality_profile": {"issues": []}},
            0.82,
        )
        landscape = _professional_adaptive_strength(
            {"orientation": "landscape", "quality_profile": {"issues": []}},
            0.82,
        )
        self.assertGreater(landscape, general)

    def test_archival_candidate_uses_conservative_strength(self):
        normal = _professional_adaptive_strength(
            {"blurry": True}, 0.82
        )
        archival = _professional_adaptive_strength(
            {"blurry": True, "archival_candidate": True}, 0.82
        )
        self.assertLess(archival, normal)

    def test_portrait_detail_finish_uses_bounded_output(self):
        image = np.full((24, 32, 3), 128, dtype=np.uint8)
        result = _professional_color_detail(
            image.copy(),
            {"portrait": True, "noisy": True, "blur_need": 0.6},
            0.82,
        )
        self.assertEqual(result.shape, image.shape)
        self.assertEqual(result.dtype, np.uint8)
        np.testing.assert_array_equal(image, np.full_like(image, 128))


class AdaptiveQualityProfileTests(unittest.TestCase):
    def test_archival_candidate_is_described_as_a_hint_not_a_fact(self):
        profile = _build_quality_profile({
            "archival_candidate": True,
            "compressed": True,
        })
        self.assertEqual(profile["content_type"], "archival_candidate")
        self.assertIn(
            "Apply gentle monochrome/archival-style tonal cleanup",
            profile["operations"],
        )


class ProfessionalFaceProtectionTests(unittest.TestCase):
    def test_custom_face_protection_blend_is_used_and_reported(self):
        source = np.full((8, 8, 3), 80, dtype=np.uint8)
        restored = np.full_like(source, 140)
        mask = np.full((8, 8), 255, dtype=np.uint8)

        with patch("ml_engine._get_session", return_value=object()), patch(
            "ml_engine._run_tiled", return_value=restored.copy()
        ), patch(
            "ml_engine._build_face_protection_mask", return_value=(mask, 1)
        ), patch(
            "ml_engine._adaptive_ai_blend_strength", return_value=0.80
        ):
            output, metadata = ml_upscale_detailed(
                source,
                scale=1.0,
                face_protection_blend=0.38,
            )

        self.assertEqual(output.shape, source.shape)
        self.assertEqual(metadata["stage1_face_blend"], 0.38)
        self.assertEqual(metadata["stage1_faces_protected"], 1)


if __name__ == "__main__":
    unittest.main()



class UltraClarityPipelineSelectionTests(unittest.TestCase):
    def test_ultra_deblur_triggers_for_very_blurry_images(self):
        self.assertTrue(ultra_should_deblur({"very_blurry": True, "sharp": 140}))

    def test_ultra_deblur_skips_moderate_softness_for_speed(self):
        self.assertFalse(ultra_should_deblur({"sharp": 60, "blur_need": 0.2}))

    def test_ultra_deblur_skips_borderline_blur_for_speed(self):
        self.assertFalse(ultra_should_deblur({"sharp": 50, "blur_need": 0.75}))

    def test_ultra_deblur_triggers_only_for_severe_blur_threshold(self):
        self.assertTrue(ultra_should_deblur({"sharp": 30, "blur_need": 0.9}))

    def test_ultra_deblur_skips_clear_images(self):
        self.assertFalse(ultra_should_deblur({"sharp": 180, "blur_need": 0.2}))



class UltraClarityFinishTests(unittest.TestCase):
    def test_ultra_finish_returns_bounded_full_frame_image(self):
        from enhancement_engine import _ultra_clarity_finish

        y, x = np.indices((96, 128))
        source = np.stack(
            (70 + x // 3, 75 + y // 3, 82 + (x + y) // 6),
            axis=2,
        ).clip(0, 255).astype(np.uint8)
        info = {
            "blur_need": 0.75, "noise": 1.0, "noisy": False,
            "portrait": False, "low_contrast": True, "dull": True,
        }
        result = _ultra_clarity_finish(source, info, 0.75)

        self.assertEqual(result.shape, source.shape)
        self.assertEqual(result.dtype, np.uint8)
        self.assertTrue(np.isfinite(result).all())
        self.assertGreater(float(result.mean()), float(source.mean()))

    def test_ultra_finish_recovers_fine_and_mid_scale_edges(self):
        from enhancement_engine import _ultra_clarity_finish

        source = np.zeros((96, 128, 3), dtype=np.uint8)
        source[:, 32:64] = 120
        source[:, 64:96] = 190
        source[:, 96:] = 235
        softened = cv2.GaussianBlur(source, (0, 0), 1.6)
        info = {
            "blur_need": 0.8, "noise": 0.0, "noisy": False,
            "portrait": False, "low_contrast": False, "dull": False,
        }
        result = _ultra_clarity_finish(softened, info, 0.75)

        before = float(np.mean(np.abs(
            cv2.Laplacian(cv2.cvtColor(softened, cv2.COLOR_BGR2GRAY), cv2.CV_32F)
        )))
        after = float(np.mean(np.abs(
            cv2.Laplacian(cv2.cvtColor(result, cv2.COLOR_BGR2GRAY), cv2.CV_32F)
        )))
        self.assertEqual(result.shape, softened.shape)
        self.assertGreater(after, before)

    def test_ultra_finish_is_more_conservative_for_noisy_portraits(self):
        from enhancement_engine import _ultra_clarity_finish

        rng = np.random.default_rng(77)
        source = np.clip(
            118 + rng.normal(0, 5, (80, 80, 3)), 0, 255
        ).astype(np.uint8)
        common = {"blur_need": 0.7, "noise": 10.0, "noisy": True}
        portrait = _ultra_clarity_finish(
            source, {**common, "portrait": True}, 0.75
        )
        landscape = _ultra_clarity_finish(
            source, {**common, "portrait": False}, 0.75
        )
        self.assertEqual(portrait.shape, source.shape)
        self.assertEqual(landscape.shape, source.shape)
        self.assertLessEqual(
            float(np.std(portrait.astype(np.float32))),
            float(np.std(landscape.astype(np.float32))) + 0.5,
        )


class UltraClaritySpeedTests(unittest.TestCase):
    def test_ultra_tile_override_is_forwarded_to_ai_inference(self):
        source = np.full((48, 64, 3), 120, dtype=np.uint8)
        with patch("ml_engine._get_session", return_value=object()), patch(
            "ml_engine._run_tiled", return_value=source.copy()
        ) as run_tiled, patch(
            "ml_engine._build_face_protection_mask", return_value=(None, 0)
        ):
            output, metadata = ml_upscale_detailed(
                source, scale=1.0, tile_size=384
            )

        self.assertEqual(output.shape, source.shape)
        self.assertEqual(run_tiled.call_args.args[2], 384)

    def test_tile_override_rejects_unsafe_or_invalid_values(self):
        source = np.full((24, 32, 3), 120, dtype=np.uint8)
        with patch("ml_engine._get_session", return_value=object()):
            with self.assertRaises(ValueError):
                ml_upscale_detailed(source, scale=1.0, tile_size=32)


class UltraClarityControlsTests(unittest.TestCase):
    def test_ultra_preclean_is_noop_for_clean_image(self):
        from enhancement_engine import _ultra_clarity_preclean

        image = np.random.default_rng(8).integers(0, 256, (32, 40, 3), dtype=np.uint8)
        result = _ultra_clarity_preclean(
            image, {"noise": 1.0, "noisy": False, "compressed": False}
        )
        np.testing.assert_array_equal(result, image)

    def test_ultra_preclean_reduces_variation_without_changing_dimensions(self):
        from enhancement_engine import _ultra_clarity_preclean

        rng = np.random.default_rng(9)
        image = np.clip(
            120 + rng.normal(0, 9, (48, 64, 3)), 0, 255
        ).astype(np.uint8)
        result = _ultra_clarity_preclean(
            image, {"noise": 12.0, "noisy": True, "compressed": False}
        )
        self.assertEqual(result.shape, image.shape)
        self.assertEqual(result.dtype, np.uint8)
        self.assertLess(float(result.std()), float(image.std()))

    def test_ai_blend_strength_override_is_applied(self):
        source = np.full((8, 8, 3), 80, dtype=np.uint8)
        restored = np.full_like(source, 180)
        with patch("ml_engine._get_session", return_value=object()), patch(
            "ml_engine._run_tiled", return_value=restored.copy()
        ), patch(
            "ml_engine._build_face_protection_mask", return_value=(None, 0)
        ):
            output, metadata = ml_upscale_detailed(
                source, scale=1.0, ai_blend_strength=0.60
            )
        self.assertEqual(output.shape, source.shape)
        self.assertTrue(np.all(output == 140))
