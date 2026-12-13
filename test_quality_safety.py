"""Fast, model-free regression tests for NEXORA's source-aware AI blend.

Run with:
    python -m unittest test_quality_safety.py
These tests do not download models or claim to verify facial identity.
"""
import unittest

import numpy as np
import cv2
from PIL import Image

from edit_studio import (
    DEFAULTS,
    _clear_custom_background_state,
    _persist_param_value,
    _saved_params,
    _params_from_state,
    _save_tool_widget_values,
    _set_param_values,
    _reset_param_values,
    image_download_factory,
    apply_adjustments,
    apply_studio_pipeline,
    _cached_measurement,
    _cached_studio_preview,
    _clear_preview_caches,
    _cache_small_array,
    _make_preview_image,
    _get_cached_mask,
    _feather_subject_mask,
)

from ml_engine import (
    AI_BLEND,
    AI_BLEND_MIN,
    AI_BLEND_MAX,
    _adaptive_ai_blend_strength,
    _blend_ai_with_source,
    _build_face_protection_mask,
    ml_upscale_detailed,
    ai_deblur,
)

from unittest.mock import patch
from segmentation_engine import (
    _transform_subject,
    apply_background_replace,
    make_preset_background,
    _normalize_segmentation_input,
    predict_subject_mask,
)


class SegmentationInputNormalizationTests(unittest.TestCase):
    def test_uint8_normalization_matches_previous_float32_result(self):
        rng = np.random.default_rng(2026)
        pixels = rng.integers(0, 256, size=(19, 23, 3), dtype=np.uint8)

        expected = pixels.astype(np.float32) / 255.0
        actual = _normalize_segmentation_input(pixels)

        self.assertEqual(actual.dtype, np.float32)
        np.testing.assert_array_equal(actual, expected)
        self.assertGreaterEqual(float(actual.min()), 0.0)
        self.assertLessEqual(float(actual.max()), 1.0)

    def test_segmentation_rejects_empty_rgb_before_loading_model(self):
        with patch("segmentation_engine._get_session") as get_session:
            with self.assertRaises(ValueError):
                predict_subject_mask(np.empty((0, 8, 3), dtype=np.uint8))
        get_session.assert_not_called()

    def test_segmentation_rejects_non_uint8_rgb_before_loading_model(self):
        with patch("segmentation_engine._get_session") as get_session:
            with self.assertRaises(ValueError):
                predict_subject_mask(np.zeros((8, 8, 3), dtype=np.float32))
        get_session.assert_not_called()


class BackgroundSubjectMemoryTests(unittest.TestCase):
    def test_default_subject_transform_reuses_uint8_source(self):
        image = np.full((24, 32, 3), 120, dtype=np.uint8)
        mask = np.full((24, 32), 0.75, dtype=np.float32)

        foreground, alpha = _transform_subject(image, mask)

        self.assertIs(foreground, image)
        self.assertEqual(foreground.dtype, np.uint8)
        self.assertEqual(alpha.dtype, np.float32)
        np.testing.assert_allclose(alpha, mask)

    def test_default_transform_clips_float_mask_without_mutating_input(self):
        image = np.full((3, 4, 3), 90, dtype=np.uint8)
        mask = np.array(
            [[-0.5, 0.0, 0.25, 0.5],
             [0.75, 1.0, 1.25, 1.5],
             [0.2, 0.4, 0.6, 0.8]],
            dtype=np.float32,
        )
        original_mask = mask.copy()

        foreground, alpha = _transform_subject(image, mask)

        self.assertIs(foreground, image)
        self.assertEqual(alpha.dtype, np.float32)
        self.assertTrue(np.all(alpha >= 0.0))
        self.assertTrue(np.all(alpha <= 1.0))
        np.testing.assert_array_equal(
            alpha,
            np.clip(original_mask, 0.0, 1.0),
        )
        np.testing.assert_array_equal(mask, original_mask)

    def test_default_background_replacement_preserves_rgb_and_alpha(self):
        image = np.full((12, 16, 3), 120, dtype=np.uint8)
        mask = np.full((12, 16), 0.5, dtype=np.float32)

        result = apply_background_replace(
            image,
            mask,
            bg_choice="Transparent (PNG)",
        )

        self.assertEqual(result.shape, (12, 16, 4))
        np.testing.assert_array_equal(result[:, :, :3], image)
        self.assertTrue(np.all(result[:, :, 3] == 128))



class CoverResizeMemoryTests(unittest.TestCase):
    def test_cover_resize_pixels_match_reference_crop(self):
        source = np.arange(7 * 11 * 3, dtype=np.uint8).reshape(7, 11, 3)
        target_w, target_h = 8, 8
        bh, bw = source.shape[:2]
        scale = max(target_w / bw, target_h / bh)
        nw, nh = max(1, int(round(bw * scale))), max(1, int(round(bh * scale)))
        resized = cv2.resize(source, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
        y0 = max(0, (nh - target_h) // 2)
        x0 = max(0, (nw - target_w) // 2)
        expected = resized[y0:y0 + target_h, x0:x0 + target_w].copy()

        from segmentation_engine import _cover_resize
        actual = _cover_resize(source, target_w, target_h)

        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(actual.shape, (target_h, target_w, 3))
        self.assertEqual(actual.dtype, np.uint8)

    def test_custom_background_conversion_remains_float32_and_pixel_exact(self):
        source = np.zeros((5, 9, 3), dtype=np.uint8)
        custom = np.arange(7 * 11 * 3, dtype=np.uint8).reshape(7, 11, 3)
        mask = np.zeros((5, 9), dtype=np.float32)

        from segmentation_engine import _cover_resize
        expected_bg = _cover_resize(custom, 9, 5).astype(np.float32)
        expected = expected_bg.astype(np.uint8)

        actual = apply_background_replace(
            source,
            mask,
            bg_choice="Custom Uploaded Image",
            custom_bg_rgb=custom,
        )

        np.testing.assert_array_equal(actual, expected)


class BackgroundCompositeMemoryTests(unittest.TestCase):
    def test_background_composite_matches_reference_pixels(self):
        image = np.array(
            [[[20, 80, 140], [200, 120, 40]], [[10, 30, 90], [250, 220, 180]]],
            dtype=np.uint8,
        )
        mask = np.array([[0.0, 0.25], [0.5, 1.0]], dtype=np.float32)
        original_image = image.copy()
        original_mask = mask.copy()
        background = np.array([100, 150, 200], dtype=np.float32)
        alpha = mask[:, :, None]
        expected = np.clip(
            image.astype(np.float32) * alpha
            + background[None, None, :] * (1.0 - alpha),
            0,
            255,
        ).astype(np.uint8)

        actual = apply_background_replace(
            image,
            mask,
            bg_choice="Custom Color",
            custom_color="#6496C8",
        )

        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(image, original_image)
        np.testing.assert_array_equal(mask, original_mask)

    def test_composite_preserves_exact_foreground_and_background_endpoints(self):
        image = np.full((3, 4, 3), [12, 34, 56], dtype=np.uint8)
        mask = np.zeros((3, 4), dtype=np.float32)
        mask[:, 0] = 1.0

        result = apply_background_replace(
            image,
            mask,
            bg_choice="Custom Color",
            custom_color="#C86432",
        )

        np.testing.assert_array_equal(result[:, 0], image[:, 0])
        expected_background = np.broadcast_to(
            np.array([200, 100, 50], dtype=np.uint8),
            result[:, 1:].shape,
        )
        np.testing.assert_array_equal(result[:, 1:], expected_background)


class PresetBackgroundMemoryTests(unittest.TestCase):
    def _reference_background(self, w, h, preset_name):
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        yn = yy / max(1.0, float(h - 1))
        xn = xx / max(1.0, float(w - 1))
        dist = np.sqrt((xn - 0.5) ** 2 + (yn - 0.42) ** 2)

        if preset_name == "Studio Blue-Purple Glow":
            top = np.array([15, 28, 72], np.float32)
            bot = np.array([42, 20, 82], np.float32)
            bg = top * (1 - yn[:, :, None]) + bot * yn[:, :, None]
            glow = np.exp(-((xn - 0.5) ** 2 + (yn - 0.35) ** 2) / 0.14)[:, :, None]
            bg = bg + glow * np.array([45, 110, 210], np.float32)
        elif preset_name == "Soft Daylight Bokeh":
            c1 = np.array([196, 224, 248], np.float32)
            c2 = np.array([128, 174, 216], np.float32)
            bg = c1 * (1 - yn[:, :, None]) + c2 * yn[:, :, None]
            glow = np.exp(-dist ** 2 / 0.25)[:, :, None]
            bg = bg + glow * np.array([35, 35, 28], np.float32)
        elif preset_name == "Warm Sunset Studio":
            c1 = np.array([252, 184, 128], np.float32)
            c2 = np.array([92, 46, 86], np.float32)
            bg = c1 * (1 - yn[:, :, None]) + c2 * yn[:, :, None]
        else:
            center = np.array([48, 62, 92], np.float32)
            edge = np.array([10, 14, 26], np.float32)
            t = np.clip(dist * 1.45, 0.0, 1.0)[:, :, None]
            bg = center * (1 - t) + edge * t

        return np.clip(bg, 0, 255).astype(np.uint8)

    def test_all_studio_presets_match_previous_pixel_output(self):
        presets = (
            "Studio Blue-Purple Glow",
            "Soft Daylight Bokeh",
            "Warm Sunset Studio",
            "Dark Luxury Vignette",
        )
        for preset in presets:
            with self.subTest(preset=preset):
                expected = self._reference_background(37, 23, preset)
                actual = make_preset_background(37, 23, preset)
                np.testing.assert_array_equal(actual, expected)

    def test_preset_background_supports_single_pixel_dimensions(self):
        for width, height in ((1, 1), (1, 8), (9, 1)):
            with self.subTest(size=(width, height)):
                result = make_preset_background(width, height, "Studio Blue-Purple Glow")
                self.assertEqual(result.shape, (height, width, 3))
                self.assertEqual(result.dtype, np.uint8)


class ProStudioSegmentationMaskCacheTests(unittest.TestCase):
    def test_feather_changes_reuse_one_base_segmentation_result(self):
        state = {
            "ps_src_id": "source-1",
            "ps_ai_applied": False,
            "ps_seg_cache": {},
        }
        image = np.zeros((64, 80, 3), dtype=np.uint8)
        base_mask = np.zeros((64, 80), dtype=np.float32)
        base_mask[12:52, 16:64] = 1.0
        params = dict(DEFAULTS)

        with patch("edit_studio.st.session_state", state), patch(
            "edit_studio.segmentation_engine.predict_subject_mask",
            return_value=base_mask,
        ) as predict:
            soft = _get_cached_mask(image, params, feather=2)
            softer = _get_cached_mask(image, params, feather=6)

        predict.assert_called_once_with(image, edge_feather=0)
        self.assertEqual(len(state["ps_seg_cache"]), 1)
        self.assertIs(next(iter(state["ps_seg_cache"].values())), base_mask)
        self.assertEqual(soft.shape, base_mask.shape)
        self.assertEqual(softer.shape, base_mask.shape)
        self.assertFalse(np.array_equal(soft, softer))

    def test_zero_feather_returns_base_mask_without_extra_blur(self):
        mask = np.zeros((16, 20), dtype=np.float32)
        mask[4:12, 5:15] = 1.0

        result = _feather_subject_mask(mask, 0)

        self.assertIs(result, mask)

    def test_segmentation_cache_invalidates_when_source_changes(self):
        state = {
            "ps_src_id": "source-1",
            "ps_ai_applied": False,
            "ps_seg_cache": {},
        }
        image = np.zeros((64, 80, 3), dtype=np.uint8)
        params = dict(DEFAULTS)
        mask_a = np.zeros((64, 80), dtype=np.float32)
        mask_b = np.ones((64, 80), dtype=np.float32)

        with patch("edit_studio.st.session_state", state), patch(
            "edit_studio.segmentation_engine.predict_subject_mask",
            side_effect=[mask_a, mask_b],
        ) as predict:
            first = _get_cached_mask(image, params, feather=3)
            state["ps_src_id"] = "source-2"
            second = _get_cached_mask(image, params, feather=3)

        self.assertEqual(predict.call_count, 2)
        self.assertEqual(first.shape, mask_a.shape)
        self.assertEqual(second.shape, mask_b.shape)
        np.testing.assert_allclose(first, mask_a, atol=0.2)
        np.testing.assert_allclose(second, mask_b, atol=0.2)


class ProStudioSkipUnusedSegmentationTests(unittest.TestCase):
    def test_zero_intensity_background_blur_skips_segmentation(self):
        state = {"ps_cache": {}, "ps_seg_error": None}
        image = np.zeros((32, 40, 3), dtype=np.uint8)
        params = dict(DEFAULTS)
        params["bg_blur_on"] = True
        params["bg_blur_amount"] = 0

        with patch("edit_studio.st.session_state", state), patch(
            "edit_studio.segmentation_engine.predict_subject_mask"
        ) as predict:
            result = apply_studio_pipeline(image, params)

        predict.assert_not_called()
        self.assertIs(result, image)

    def test_background_removal_still_runs_segmentation(self):
        state = {
            "ps_cache": {},
            "ps_seg_cache": {},
            "ps_src_id": "source-1",
            "ps_ai_applied": False,
            "ps_bg_choice": "Pure White",
            "ps_bg_hex": "#FFFFFF",
            "ps_bg_custom_arr": None,
        }
        image = np.zeros((32, 40, 3), dtype=np.uint8)
        mask = np.ones((32, 40), dtype=np.float32)
        replacement = np.full_like(image, 255)
        params = dict(DEFAULTS)
        params["bg_rem_on"] = True
        params["bg_blur_on"] = True
        params["bg_blur_amount"] = 0

        with patch("edit_studio.st.session_state", state), patch(
            "edit_studio.segmentation_engine.predict_subject_mask",
            return_value=mask,
        ) as predict, patch(
            "edit_studio.segmentation_engine.apply_background_replace",
            return_value=replacement,
        ):
            result = apply_studio_pipeline(image, params)

        predict.assert_called_once_with(image, edge_feather=0)
        np.testing.assert_array_equal(result, replacement)


class ProStudioPreviewImageTests(unittest.TestCase):
    def test_preview_is_bounded_without_mutating_original(self):
        original = Image.new("RGB", (2400, 1200), (20, 40, 60))
        original_size = original.size

        preview = _make_preview_image(original, max_side=1000)

        self.assertEqual(preview.size, (1000, 500))
        self.assertEqual(original.size, original_size)
        self.assertEqual(original.getpixel((0, 0)), (20, 40, 60))

    def test_small_image_keeps_its_original_dimensions(self):
        original = Image.new("RGB", (320, 240), (10, 20, 30))

        preview = _make_preview_image(original, max_side=1000)

        self.assertEqual(preview.size, original.size)
        self.assertEqual(preview.getpixel((0, 0)), original.getpixel((0, 0)))


class ProStudioBoundedArrayCacheTests(unittest.TestCase):
    def test_cache_retains_only_one_small_array(self):
        cache = {"older": np.zeros((4, 4), dtype=np.float32)}
        current = np.ones((8, 8), dtype=np.float32)

        returned = _cache_small_array(cache, "current", current, max_pixels=100)

        self.assertIs(returned, current)
        self.assertEqual(list(cache.keys()), ["current"])
        self.assertIs(cache["current"], current)

    def test_large_full_resolution_array_is_not_retained(self):
        cache = {"older": np.zeros((4, 4), dtype=np.float32)}
        large = np.zeros((1200, 1600), dtype=np.float32)

        returned = _cache_small_array(cache, "large", large, max_pixels=1_500_000)

        self.assertIs(returned, large)
        self.assertEqual(cache, {})

    def test_non_array_values_are_not_cached(self):
        cache = {"older": np.zeros((4, 4), dtype=np.float32)}

        _cache_small_array(cache, "value", {"not": "an array"})

        self.assertEqual(cache, {})


class SourceAwareBlendTests(unittest.TestCase):
    def setUp(self):
        self.ai = np.full((8, 8, 3), 200, dtype=np.uint8)
        self.source = np.full((8, 8, 3), 100, dtype=np.uint8)

    def test_default_blend_retains_ten_percent_source(self):
        self.assertAlmostEqual(AI_BLEND, 0.90)
        result = _blend_ai_with_source(self.ai, self.source)
        self.assertTrue(np.all(result == 190))

    def test_adaptive_blend_stays_within_safe_bounds(self):
        sharp = np.indices((64, 64)).sum(axis=0) % 2
        sharp = np.repeat((sharp * 255).astype(np.uint8)[:, :, None], 3, axis=2)
        soft = np.full((64, 64, 3), 128, dtype=np.uint8)

        sharp_weight = _adaptive_ai_blend_strength(sharp)
        soft_weight = _adaptive_ai_blend_strength(soft)

        self.assertGreaterEqual(sharp_weight, AI_BLEND_MIN)
        self.assertLessEqual(sharp_weight, AI_BLEND_MAX)
        self.assertGreaterEqual(soft_weight, AI_BLEND_MIN)
        self.assertLessEqual(soft_weight, AI_BLEND_MAX)
        self.assertLess(sharp_weight, soft_weight)

    def test_adaptive_blend_rejects_invalid_source(self):
        with self.assertRaises(ValueError):
            _adaptive_ai_blend_strength(np.zeros((8, 8), dtype=np.uint8))

    def test_adaptive_blend_handles_tiny_source(self):
        tiny = np.zeros((2, 2, 3), dtype=np.uint8)
        self.assertEqual(_adaptive_ai_blend_strength(tiny), AI_BLEND_MAX)

    def test_zero_ai_weight_returns_source(self):
        result = _blend_ai_with_source(self.ai, self.source, blend=0.0)
        np.testing.assert_array_equal(result, self.source)

    def test_full_ai_weight_returns_ai(self):
        result = _blend_ai_with_source(self.ai, self.source, blend=1.0)
        np.testing.assert_array_equal(result, self.ai)

    def test_mismatched_shapes_are_rejected(self):
        with self.assertRaises(ValueError):
            _blend_ai_with_source(self.ai, self.source[:4])

    def test_non_uint8_input_is_rejected(self):
        with self.assertRaises(ValueError):
            _blend_ai_with_source(self.ai.astype(np.float32), self.source)

    def test_non_finite_weight_is_rejected(self):
        with self.assertRaises(ValueError):
            _blend_ai_with_source(self.ai, self.source, blend=float("nan"))


class RestorationCleanupRegressionTests(unittest.TestCase):
    def test_detailed_upscale_uses_target_sized_inference_canvas(self):
        # Model-free regression: tiled inference now returns the requested
        # target size directly, rather than allocating a full 4x canvas.
        source = np.full((8, 8, 3), 80, dtype=np.uint8)
        restored = np.full((8, 8, 3), 120, dtype=np.uint8)

        with patch("ml_engine._get_session", return_value=object()), patch(
            "ml_engine._run_tiled", return_value=restored.copy()
        ) as run_tiled, patch(
            "ml_engine._detect_faces_with_landmarks", return_value=[]
        ):
            output, metadata = ml_upscale_detailed(source, scale=1.0)

        run_tiled.assert_called_once()
        self.assertEqual(run_tiled.call_args.kwargs["output_size"], (8, 8))
        self.assertEqual(output.shape, source.shape)
        self.assertEqual(metadata["output_size"], (8, 8))
        self.assertIn("ai_blend", metadata)

    def test_large_source_reaches_tiled_inference_without_model_side_downscale(self):
        # The default model's former max_side was 1024px. Adaptive tiles must
        # now process this 1600px source directly rather than shrinking it first.
        source = np.full((1200, 1600, 3), 80, dtype=np.uint8)
        restored = np.full_like(source, 120)

        with patch("ml_engine._get_session", return_value=object()), patch(
            "ml_engine._run_tiled", return_value=restored.copy()
        ) as run_tiled, patch(
            "ml_engine._build_face_protection_mask", return_value=(None, 0)
        ):
            output, metadata = ml_upscale_detailed(source, scale=1.0)

        self.assertEqual(run_tiled.call_args.args[1].shape, source.shape)
        self.assertEqual(run_tiled.call_args.kwargs["output_size"], (1600, 1200))
        self.assertEqual(output.shape, source.shape)
        self.assertEqual(metadata["orig_size"], (1600, 1200))

    def test_output_is_capped_to_configured_maximum_side(self):
        source = np.full((8, 8, 3), 80, dtype=np.uint8)
        restored = np.full((4, 4, 3), 120, dtype=np.uint8)

        with patch("ml_engine.config.MAX_OUTPUT_SIDE", 4), patch(
            "ml_engine._get_session", return_value=object()
        ), patch("ml_engine._run_tiled", return_value=restored.copy()) as run_tiled, patch(
            "ml_engine._build_face_protection_mask", return_value=(None, 0)
        ):
            output, metadata = ml_upscale_detailed(source, scale=1.0)

        self.assertEqual(run_tiled.call_args.kwargs["output_size"], (4, 4))
        self.assertEqual(output.shape, (4, 4, 3))
        self.assertEqual(metadata["output_size"], (4, 4))


    def test_optional_face_model_failure_keeps_stage_one_result(self):
        source = np.full((8, 8, 3), 80, dtype=np.uint8)
        restored = np.full_like(source, 120)

        with patch("ml_engine._get_session", return_value=object()), patch(
            "ml_engine._run_tiled", return_value=restored.copy()
        ), patch(
            "ml_engine._build_face_protection_mask", return_value=(None, 0)
        ), patch(
            "ml_engine.face_model_ready", return_value=True
        ), patch(
            "ml_engine._restore_faces_stage2", side_effect=RuntimeError("test face model failure")
        ):
            output, metadata = ml_upscale_detailed(
                source, scale=1.0, face_restore=True
            )

        self.assertEqual(output.shape, source.shape)
        self.assertEqual(output.dtype, np.uint8)
        self.assertEqual(metadata["faces_restored"], 0)
        self.assertIn("Stage 1 output was retained", metadata["gfpgan_note"])
        self.assertIn("test face model failure", metadata["gfpgan_note"])


class FaceRegionProtectionTests(unittest.TestCase):
    def setUp(self):
        self.source = np.zeros((64, 64, 3), dtype=np.uint8)

    def test_no_detected_faces_returns_no_mask(self):
        mask, count = _build_face_protection_mask(
            self.source, detections=[]
        )
        self.assertIsNone(mask)
        self.assertEqual(count, 0)

    def test_face_mask_covers_expanded_face_region(self):
        detections = [((20, 18, 18, 22), None)]
        mask, count = _build_face_protection_mask(
            self.source, detections=detections
        )
        self.assertEqual(count, 1)
        self.assertEqual(mask.dtype, np.uint8)
        self.assertEqual(mask.shape, self.source.shape[:2])
        self.assertGreater(int(mask[29, 29]), 200)

    def test_face_mask_scales_to_output_dimensions(self):
        detections = [((20, 18, 18, 22), None)]
        mask, count = _build_face_protection_mask(
            self.source, output_size=(128, 128), detections=detections
        )
        self.assertEqual(count, 1)
        self.assertEqual(mask.shape, (128, 128))
        self.assertGreater(int(mask[58, 58]), 200)

    def test_face_region_uses_lower_ai_weight_than_background(self):
        ai = np.full((8, 8, 3), 200, dtype=np.uint8)
        base = np.full((8, 8, 3), 100, dtype=np.uint8)
        mask = np.zeros((8, 8), dtype=np.uint8)
        mask[2:6, 2:6] = 255

        result = _blend_ai_with_source(
            ai, base, blend=0.90, face_mask=mask, face_blend=0.55
        )
        self.assertGreater(int(result[0, 0, 0]), int(result[3, 3, 0]))
        self.assertAlmostEqual(int(result[3, 3, 0]), 155, delta=2)

    def test_zero_ai_weight_preserves_protected_source_pixels(self):
        ai = np.full((8, 8, 3), 220, dtype=np.uint8)
        source = np.full((8, 8, 3), 70, dtype=np.uint8)
        face_mask = np.zeros((8, 8), dtype=np.uint8)
        face_mask[2:6, 2:6] = 255
        ai_before, source_before = ai.copy(), source.copy()

        result = _blend_ai_with_source(
            ai, source, blend=0.90, face_mask=face_mask, face_blend=0.0
        )

        np.testing.assert_array_equal(result[3, 3], source[3, 3])
        self.assertEqual(int(result[0, 0, 0]), 205)
        np.testing.assert_array_equal(ai, ai_before)
        np.testing.assert_array_equal(source, source_before)

    def test_invalid_face_mask_is_rejected(self):
        ai = np.full((8, 8, 3), 200, dtype=np.uint8)
        base = np.full((8, 8, 3), 100, dtype=np.uint8)
        with self.assertRaises(ValueError):
            _blend_ai_with_source(
                ai, base, face_mask=np.zeros((4, 4), dtype=np.uint8)
            )


class AdaptiveTiledInferenceTests(unittest.TestCase):
    def setUp(self):
        from ml_engine import _adaptive_tile_size, _run_tiled
        self._adaptive_tile_size = _adaptive_tile_size
        self._run_tiled = _run_tiled

    def test_adaptive_tile_size_reduces_for_large_images(self):
        small = np.zeros((1000, 1000, 3), dtype=np.uint8)
        medium = np.zeros((2500, 2500, 3), dtype=np.uint8)
        large = np.zeros((4000, 4000, 3), dtype=np.uint8)
        self.assertEqual(self._adaptive_tile_size(small, 160), 160)
        self.assertEqual(self._adaptive_tile_size(medium, 160), 128)
        self.assertEqual(self._adaptive_tile_size(large, 160), 96)

    def test_tiled_output_writes_directly_to_requested_size(self):
        source = np.full((12, 16, 3), 80, dtype=np.uint8)

        def fake_tile(_session, piece):
            return cv2.resize(piece, (piece.shape[1] * 4, piece.shape[0] * 4))

        with patch("ml_engine._run_tile", side_effect=fake_tile):
            result = self._run_tiled(
                object(), source, tile=8, pad=2, output_size=(20, 15)
            )
        self.assertEqual(result.shape, (15, 20, 3))
        self.assertEqual(result.dtype, np.uint8)

    def test_tiled_output_defaults_to_four_x(self):
        source = np.full((8, 10, 3), 80, dtype=np.uint8)

        def fake_tile(_session, piece):
            return cv2.resize(piece, (piece.shape[1] * 4, piece.shape[0] * 4))

        with patch("ml_engine._run_tile", side_effect=fake_tile):
            result = self._run_tiled(object(), source, tile=8, pad=1)
        self.assertEqual(result.shape, (32, 40, 3))

    def test_tiled_inference_honors_cancellation(self):
        source = np.zeros((8, 8, 3), dtype=np.uint8)
        with self.assertRaises(InterruptedError):
            self._run_tiled(
                object(), source, tile=8, pad=1, cancel_check=lambda: True
            )

    def test_invalid_target_size_is_rejected(self):
        source = np.zeros((8, 8, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            self._run_tiled(
                object(), source, tile=8, pad=1, output_size=(0, 32)
            )


class NAFNetSmallTileSafetyTests(unittest.TestCase):
    def test_dynamic_nafnet_tiles_are_padded_to_safe_minimum(self):
        captured = {}

        class FakeSession:
            def get_inputs(self):
                return [type("Input", (), {"name": "input", "shape": [1, 3, None, None]})()]

            def get_outputs(self):
                return [type("Output", (), {"name": "output"})()]

            def run(self, _names, feed):
                tensor = feed["input"]
                captured["shape"] = tensor.shape
                return [tensor.copy()]

        source = np.full((35, 37, 3), 90, dtype=np.uint8)
        with patch("ml_engine._get_deblur_session", return_value=FakeSession()), patch(
            "ml_engine.DEBLUR_MODEL",
            {**__import__("ml_engine").DEBLUR_MODEL, "tile": 32, "pad": 0, "max_side": 640},
        ):
            result = ai_deblur(source, strength=1.0)

        self.assertEqual(result.shape, source.shape)
        self.assertGreaterEqual(captured["shape"][2], 128)
        self.assertGreaterEqual(captured["shape"][3], 128)
        self.assertEqual(captured["shape"][2] % 32, 0)
        self.assertEqual(captured["shape"][3] % 32, 0)

    def test_dynamic_nafnet_padding_handles_single_pixel_dimension(self):
        captured = {}

        class FakeSession:
            def get_inputs(self):
                return [type("Input", (), {"name": "input", "shape": [1, 3, None, None]})()]

            def get_outputs(self):
                return [type("Output", (), {"name": "output"})()]

            def run(self, _names, feed):
                tensor = feed["input"]
                captured["shape"] = tensor.shape
                return [tensor.copy()]

        source = np.full((1, 35, 3), 90, dtype=np.uint8)
        with patch("ml_engine._get_deblur_session", return_value=FakeSession()), patch(
            "ml_engine.DEBLUR_MODEL",
            {**__import__("ml_engine").DEBLUR_MODEL, "tile": 32, "pad": 0, "max_side": 640},
        ):
            result = ai_deblur(source, strength=1.0)

        self.assertEqual(result.shape, source.shape)
        self.assertGreaterEqual(captured["shape"][2], 128)
        self.assertGreaterEqual(captured["shape"][3], 128)



class CustomBackgroundUploadStateTests(unittest.TestCase):
    def test_removed_custom_background_is_released(self):
        state = {
            "ps_bg_custom_arr": np.ones((8, 8, 3), dtype=np.uint8),
            "ps_bg_custom_sig": "bg:old.png:123:old-digest",
        }

        _clear_custom_background_state(state)

        self.assertIsNone(state["ps_bg_custom_arr"])
        self.assertIsNone(state["ps_bg_custom_sig"])


class ProStudioParameterPersistenceTests(unittest.TestCase):
    def test_parameter_values_survive_widget_removal(self):
        state = {}
        _persist_param_value(state, "brightness", 42)
        _persist_param_value(state, "contrast", 18)

        # Simulate Streamlit removing conditional widget keys after a tool closes.
        self.assertNotIn("ps_brightness", state)
        self.assertNotIn("ps_contrast", state)

        saved = _saved_params(state)
        self.assertEqual(saved["brightness"], 42)
        self.assertEqual(saved["contrast"], 18)

    def test_parameter_persistence_coerces_values(self):
        state = {}
        _persist_param_value(state, "brightness", "35")
        _persist_param_value(state, "grayscale", 1)

        saved = _saved_params(state)
        self.assertEqual(saved["brightness"], 35)
        self.assertIs(saved["grayscale"], True)

    def test_tool_values_are_saved_before_widget_keys_disappear(self):
        state = {"ps_brightness": 42, "ps_contrast": 18}
        _save_tool_widget_values(state, ("brightness", "contrast"))

        # Simulate Streamlit removing the hidden tool's widget keys.
        del state["ps_brightness"]
        del state["ps_contrast"]
        params = _params_from_state(state)

        self.assertEqual(params["brightness"], 42)
        self.assertEqual(params["contrast"], 18)

    def test_transient_widget_defaults_cannot_erase_saved_edits(self):
        state = {}
        _persist_param_value(state, "brightness", 42)
        state["ps_brightness"] = 0  # A recreated widget's default/stale value.

        params = _params_from_state(state)
        self.assertEqual(params["brightness"], 42)

    def test_snapshot_restore_updates_durable_and_widget_state(self):
        state = {}
        _set_param_values(state, {"brightness": 40, "contrast": 25})
        _set_param_values(state, {"brightness": 0, "contrast": 0})

        # Simulates restoring an earlier snapshot during Undo.
        _set_param_values(state, {"brightness": 40, "contrast": 25})
        self.assertEqual(_params_from_state(state)["brightness"], 40)
        self.assertEqual(_params_from_state(state)["contrast"], 25)
        self.assertEqual(state["ps_brightness"], 40)
        self.assertEqual(state["ps_contrast"], 25)

    def test_reset_one_tool_preserves_other_tool_edits(self):
        state = {}
        _set_param_values(state, {"brightness": 40, "contrast": 25, "sharpness": 35})
        _reset_param_values(state, ("contrast",))

        params = _params_from_state(state)
        self.assertEqual(params["brightness"], 40)
        self.assertEqual(params["contrast"], DEFAULTS["contrast"])
        self.assertEqual(params["sharpness"], 35)

class ProStudioPreviewMemoryTests(unittest.TestCase):
    def test_unchanged_contiguous_preview_reuses_input_array(self):
        image = np.zeros((24, 32, 3), dtype=np.uint8)
        result = apply_adjustments(image, DEFAULTS)
        self.assertIs(result, image)

    def test_unchanged_noncontiguous_preview_returns_contiguous_array(self):
        source = np.zeros((24, 64, 3), dtype=np.uint8)
        image = source[:, ::2, :]
        self.assertFalse(image.flags["C_CONTIGUOUS"])

        result = apply_adjustments(image, DEFAULTS)

        self.assertTrue(result.flags["C_CONTIGUOUS"])
        np.testing.assert_array_equal(result, image)


class ProStudioMeasurementCacheTests(unittest.TestCase):
    def test_measurement_is_reused_for_unchanged_signature(self):
        state = {}
        image = np.zeros((8, 10, 3), dtype=np.uint8)
        expected = {"Brightness": 100.0}

        with patch("edit_studio.measure", return_value=expected) as measure_mock:
            first = _cached_measurement(state, image, "same-settings")
            second = _cached_measurement(state, image, "same-settings")

        self.assertIs(first, expected)
        self.assertIs(second, expected)
        measure_mock.assert_called_once_with(image)

    def test_measurement_recomputes_when_signature_changes(self):
        state = {}
        image = np.zeros((8, 10, 3), dtype=np.uint8)
        first_value = {"Brightness": 100.0}
        second_value = {"Brightness": 120.0}

        with patch("edit_studio.measure", side_effect=[first_value, second_value]) as measure_mock:
            first = _cached_measurement(state, image, "settings-a")
            second = _cached_measurement(state, image, "settings-b")

        self.assertIs(first, first_value)
        self.assertIs(second, second_value)
        self.assertEqual(measure_mock.call_count, 2)


class ProStudioPreviewCacheTests(unittest.TestCase):
    def test_preview_is_reused_when_inputs_are_unchanged(self):
        state = {"ps_src_id": "upload-1"}
        base = np.zeros((12, 16, 3), dtype=np.uint8)
        params = dict(DEFAULTS)
        expected = np.full((12, 16, 3), 80, dtype=np.uint8)

        with patch("edit_studio.apply_studio_pipeline", return_value=expected) as pipeline:
            first = _cached_studio_preview(state, base, params)
            second = _cached_studio_preview(state, base, params)

        self.assertIs(first, expected)
        self.assertIs(second, expected)
        pipeline.assert_called_once_with(base, params, tag="prev")

    def test_preview_recomputes_when_edit_parameters_change(self):
        state = {"ps_src_id": "upload-1"}
        base = np.zeros((12, 16, 3), dtype=np.uint8)
        first_params = dict(DEFAULTS)
        second_params = dict(DEFAULTS)
        second_params["brightness"] = 25
        first_image = np.zeros((12, 16, 3), dtype=np.uint8)
        second_image = np.full((12, 16, 3), 25, dtype=np.uint8)

        with patch(
            "edit_studio.apply_studio_pipeline",
            side_effect=[first_image, second_image],
        ) as pipeline:
            first = _cached_studio_preview(state, base, first_params)
            second = _cached_studio_preview(state, base, second_params)

        self.assertIs(first, first_image)
        self.assertIs(second, second_image)
        self.assertEqual(pipeline.call_count, 2)
        self.assertEqual(state["ps_preview_cache"]["image"] is second_image, True)

    def test_preview_cache_is_bounded_to_one_result(self):
        state = {"ps_src_id": "upload-1"}
        base = np.zeros((12, 16, 3), dtype=np.uint8)
        params = dict(DEFAULTS)
        first_image = np.zeros((12, 16, 3), dtype=np.uint8)
        second_image = np.ones((12, 16, 3), dtype=np.uint8)

        with patch(
            "edit_studio.apply_studio_pipeline",
            side_effect=[first_image, second_image],
        ):
            _cached_studio_preview(state, base, params)
            changed = dict(params)
            changed["contrast"] = 20
            _cached_studio_preview(state, base, changed)

        self.assertIs(state["ps_preview_cache"]["image"], second_image)
        self.assertEqual(len(state["ps_preview_cache"]), 2)


    def test_preview_recomputes_when_source_or_ai_base_changes(self):
        state = {"ps_src_id": "source-a", "ps_ai_applied": False}
        base = np.zeros((12, 16, 3), dtype=np.uint8)
        params = dict(DEFAULTS)
        original_preview = np.zeros((12, 16, 3), dtype=np.uint8)
        ai_preview = np.ones((12, 16, 3), dtype=np.uint8)

        with patch(
            "edit_studio.apply_studio_pipeline",
            side_effect=[original_preview, ai_preview, original_preview],
        ) as pipeline:
            first = _cached_studio_preview(state, base, params)
            state["ps_ai_applied"] = True
            second = _cached_studio_preview(state, base, params)
            state["ps_src_id"] = "source-b"
            third = _cached_studio_preview(state, base, params)

        self.assertIs(first, original_preview)
        self.assertIs(second, ai_preview)
        self.assertIs(third, original_preview)
        self.assertEqual(pipeline.call_count, 3)

    def test_explicit_cache_cleanup_releases_preview_and_measurement(self):
        preview = np.zeros((12, 16, 3), dtype=np.uint8)
        state = {
            "ps_preview_cache": {"signature": "old", "image": preview},
            "ps_measurement_cache": {"signature": "old", "value": {"Brightness": 1}},
            "unrelated_state": "keep",
        }

        _clear_preview_caches(state)

        self.assertNotIn("ps_preview_cache", state)
        self.assertNotIn("ps_measurement_cache", state)
        self.assertEqual(state["unrelated_state"], "keep")


class ProStudioDeferredDownloadTests(unittest.TestCase):
    def test_image_encoding_waits_until_download_callback_runs(self):
        image = np.zeros((8, 10, 3), dtype=np.uint8)
        with patch("edit_studio.encode", return_value=b"encoded") as encode_mock:
            download = image_download_factory(image, "PNG", 90)
            encode_mock.assert_not_called()

            self.assertEqual(download(), b"encoded")
            encode_mock.assert_called_once_with(image, "PNG", 90)

    def test_deferred_download_supports_png_jpeg_and_webp(self):
        image = np.full((8, 10, 3), 120, dtype=np.uint8)

        png = image_download_factory(image, "PNG")()
        jpeg = image_download_factory(image, "JPEG", 94)()
        webp = image_download_factory(image, "WEBP", 90)()

        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertTrue(jpeg.startswith(b"\xff\xd8"))
        self.assertEqual(webp[:4], b"RIFF")
        self.assertEqual(webp[8:12], b"WEBP")


if __name__ == "__main__":
    unittest.main()
