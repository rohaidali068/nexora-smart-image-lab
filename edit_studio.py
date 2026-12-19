"""
NEXORA Smart Image Lab - edit_studio.py
NEXORA PRO STUDIO: non-destructive manual editing + Real-ESRGAN/NAFNet AI Ultra Restore
+ separate Background Blur and Background Remover & Changer tools (U2-Net ONNX),
with direct instant full-resolution Download (no 'Prepare Full Export' step).
"""
import hashlib
import io
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageOps

import config
import ml_engine
import segmentation_engine
from enhancement_engine import analyze_image, _noise_sigma

# ----------------------------------------------------------------------
# Parameter metadata
# ----------------------------------------------------------------------
PARAMS = [
    ("brightness", "Brightness", -100, 100, 0, 1, "Adjust overall lightness (-100 to +100)."),
    ("contrast", "Contrast", -100, 100, 0, 1, "Increase or soften tonal contrast (-100 to +100)."),
    ("sharpness", "Sharpness", 0, 100, 0, 1, "Crisp fine edges using luminance-only sharpening (0 to 100)."),
    ("clarity", "Clarity", -100, 100, 0, 1, "Mid-tone local texture contrast (-100 to +100)."),
    ("blur", "Blur", 0.0, 20.0, 0.0, 0.5, "Smooth Gaussian blur radius (0 to 20)."),
    ("grayscale", "Grayscale", False, True, False, True, "Convert photo to black & white."),
    ("rotate", "Rotation (degrees)", 0, 270, 0, 90, "Rotate photo clockwise (0, 90, 180, 270)."),
    ("flip_h", "Flip Horizontal", False, True, False, True, "Mirror image left-to-right."),
    ("flip_v", "Flip Vertical", False, True, False, True, "Mirror image top-to-bottom."),
    ("saturation", "Saturation", -100, 100, 0, 1, "Boost or reduce all color intensity (-100 to +100)."),
    ("exposure", "Exposure (EV)", -3.0, 3.0, 0.0, 0.05, "Camera-style exposure compensation (-3 to +3 EV)."),
    ("highlights", "Highlights", -100, 100, 0, 1, "Recover or lift bright sky & highlights (-100 to +100)."),
    ("shadows", "Shadows", -100, 100, 0, 1, "Lift dark areas to reveal hidden details (-100 to +100)."),
    ("temperature", "Temperature", -100, 100, 0, 1, "Cooler blue (-100) to warmer amber (+100)."),
    ("noise", "Noise Reduction", 0, 100, 0, 1, "Clean digital grain and ISO noise (0 to 100)."),
    ("vibrance", "Vibrance", -100, 100, 0, 1, "Lift muted colors without oversaturating skin tones."),
    ("tint", "Tint", -100, 100, 0, 1, "Shift green (-100) to magenta (+100)."),
    ("dehaze", "Dehaze", 0, 100, 0, 1, "Cut through fog and atmospheric haze (0 to 100)."),
    ("gamma", "Gamma", 0.5, 2.0, 1.0, 0.01, "Mid-tone brightness curve (0.5 to 2.0)."),
    ("fade", "Fade", 0, 100, 0, 1, "Soft matte film blacks (0 to 100)."),
    ("vignette", "Vignette", -100, 100, 0, 1, "Darken (+100) or brighten (-100) outer edges."),
    ("crop_top", "Crop Top (%)", 0, 45, 0, 1, "Trim percentage from the top edge."),
    ("crop_bottom", "Crop Bottom (%)", 0, 45, 0, 1, "Trim percentage from the bottom edge."),
    ("crop_left", "Crop Left (%)", 0, 45, 0, 1, "Trim percentage from the left edge."),
    ("crop_right", "Crop Right (%)", 0, 45, 0, 1, "Trim percentage from the right edge."),
    ("bg_blur_on", "Enable AI Background Blur", False, True, False, True, "Keep subject sharp and blur only background."),
    ("bg_blur_amount", "Blur Intensity", 0, 50, 20, 1, "Portrait bokeh depth blur strength."),
    ("bg_blur_feather", "Edge Feather", 0, 10, 3, 1, "Softens boundary around hair and clothing."),
    ("bg_blur_warmth", "Background Warmth", -20, 20, 0, 1, "Subtle cool/warm tone on blurred background."),
    ("bg_rem_on", "Enable Background Remover / Changer", False, True, False, True, "Remove or replace background using U2-Net AI."),
    ("bg_rem_feather", "Subject Edge Feather", 0, 10, 3, 1, "Smooths cutout border around hair & shoulders."),
    ("bg_rem_scale", "Subject Size (%)", 40, 160, 100, 2, "Resize subject on the new background."),
    ("bg_rem_x", "Subject Horizontal (%)", -50, 50, 0, 1, "Move subject left or right."),
    ("bg_rem_y", "Subject Vertical (%)", -50, 50, 0, 1, "Move subject up or down."),
]
DEFAULTS = {p[0]: p[4] for p in PARAMS}
META = {p[0]: p for p in PARAMS}

TOOLS = [
    ("brightness", "☀️ Brightness", ["brightness"]),
    ("contrast", "🎚️ Contrast", ["contrast"]),
    ("sharpness", "🔪 Sharpness", ["sharpness"]),
    ("clarity", "💎 Clarity", ["clarity"]),
    ("blur", "💧 Blur", ["blur"]),
    ("grayscale", "⬛ Grayscale", ["grayscale"]),
    ("rotate_flip", "🔄 Rotate / Flip", ["rotate", "flip_h", "flip_v"]),
    ("saturation", "🎨 Saturation", ["saturation"]),
    ("exposure", "📷 Exposure", ["exposure"]),
    ("highlights", "✨ Highlights", ["highlights"]),
    ("shadows", "🌑 Shadows", ["shadows"]),
    ("temperature", "🌡️ Temperature", ["temperature"]),
    ("noise", "🔇 Noise Reduction", ["noise"]),
    ("color_enhance", "🌈 Color Enhancement", ["vibrance", "tint", "dehaze"]),
    ("crop", "✂️ Crop", ["crop_top", "crop_bottom", "crop_left", "crop_right"]),
    ("bg_blur", "🫧 Background Blur", ["bg_blur_on", "bg_blur_amount", "bg_blur_feather", "bg_blur_warmth"]),
    ("bg_remover", "🪄 Background Remover & Changer", ["bg_rem_on", "bg_rem_feather", "bg_rem_scale", "bg_rem_x", "bg_rem_y"]),
    ("ai_restore", "🤖 AI Ultra Restore (Real-ESRGAN / Deblur)", []),
    ("tone_fx", "🎞️ Tone & Film FX (Gamma / Fade / Vignette)", ["gamma", "fade", "vignette"]),
]

PREVIEW_SIDE = 1000
# Keep reusable full-frame arrays bounded for modest-memory laptops. Larger
# full-resolution exports are processed normally but are not retained in cache.
CACHE_MAX_PIXELS = 1_500_000
FORMATS = {"PNG": ("png", "image/png"), "JPEG": ("jpg", "image/jpeg"), "WEBP": ("webp", "image/webp")}


def _cache_small_array(cache, key, value, max_pixels=CACHE_MAX_PIXELS):
    """Retain at most one small image/mask array; never cache large full-res data."""
    cache.clear()
    if isinstance(value, np.ndarray) and value.ndim >= 2:
        if value.shape[0] * value.shape[1] <= max_pixels:
            cache[key] = value
    return value


def _make_preview_image(image, max_side=PREVIEW_SIDE):
    """Create a bounded preview without copying or enlarging small images."""
    if image.width <= max_side and image.height <= max_side:
        return image

    return ImageOps.contain(
        image,
        (int(max_side), int(max_side)),
        method=Image.LANCZOS,
    )

BG_CHOICE_OPTIONS = (
    ["Transparent (PNG)"]
    + list(segmentation_engine.SOLID_BG_PRESETS.keys())
    + segmentation_engine.GRADIENT_BG_PRESETS
    + ["Custom Color", "Custom Uploaded Image"]
)


# ----------------------------------------------------------------------
# Non-destructive OpenCV / NumPy adjustment engine
# ----------------------------------------------------------------------
def _luma(x):
    return 0.2126 * x[:, :, 0] + 0.7152 * x[:, :, 1] + 0.0722 * x[:, :, 2]


def _smoothstep(x, a, b):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _dehaze(x, amount):
    h, w = x.shape[:2]
    r = 400.0 / max(h, w)
    small = cv2.resize(x, (max(8, int(w * r)), max(8, int(h * r))), interpolation=cv2.INTER_AREA) if r < 1 else x
    k = max(3, int(0.03 * max(small.shape[:2])) | 1)
    kernel = np.ones((k, k), np.uint8)
    dark = cv2.erode(small.min(axis=2), kernel)
    n = max(1, int(dark.size * 0.001))
    idx = np.argpartition(dark.ravel(), -n)[-n:]
    atmos = np.clip(small.reshape(-1, 3)[idx].mean(axis=0), 0.55, 1.0)
    norm_dark = cv2.erode((small / atmos).min(axis=2), kernel)
    t = np.clip(1.0 - 0.95 * amount * norm_dark, 0.25, 1.0)
    t = cv2.GaussianBlur(t, (0, 0), max(1.0, k / 3.0))
    t = cv2.resize(t, (w, h), interpolation=cv2.INTER_LINEAR) if t.shape[:2] != (h, w) else t
    return np.clip((x - atmos) / t[:, :, None] + atmos, 0.0, 1.0)


def apply_adjustments(rgb, params, cache=None, cache_tag="prev"):
    """Apply geometric + tonal adjustments non-destructively starting from `rgb`."""
    p = dict(DEFAULTS)
    p.update(params or {})
    out = rgb

    h0, w0 = out.shape[:2]
    y0 = int(round(h0 * p["crop_top"] / 100.0))
    y1 = h0 - int(round(h0 * p["crop_bottom"] / 100.0))
    x0 = int(round(w0 * p["crop_left"] / 100.0))
    x1 = w0 - int(round(w0 * p["crop_right"] / 100.0))
    if y1 - y0 >= 16 and x1 - x0 >= 16 and (y0 > 0 or y1 < h0 or x0 > 0 or x1 < w0):
        out = out[y0:y1, x0:x1]

    rot = int(p["rotate"]) % 360
    if rot == 90:
        out = cv2.rotate(out, cv2.ROTATE_90_CLOCKWISE)
    elif rot == 180:
        out = cv2.rotate(out, cv2.ROTATE_180)
    elif rot == 270:
        out = cv2.rotate(out, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if p["flip_h"]:
        out = cv2.flip(out, 1)
    if p["flip_v"]:
        out = cv2.flip(out, 0)

    h, w = out.shape[:2]

    if p["noise"] > 0:
        key = (
            "dn", cache_tag, out.shape, rot, bool(p["flip_h"]), bool(p["flip_v"]),
            p["crop_top"], p["crop_bottom"], p["crop_left"], p["crop_right"], int(p["noise"]),
        )
        if cache is not None and key in cache:
            out = cache[key]
        else:
            strength = 2.0 + 10.0 * p["noise"] / 100.0
            big = h * w > 750_000
            out = cv2.fastNlMeansDenoisingColored(
                np.ascontiguousarray(out), None, strength, strength, 5 if big else 7, 11 if big else 17
            )
            if cache is not None:
                _cache_small_array(cache, key, out)

    tone_keys = (
        "exposure", "dehaze", "brightness", "gamma", "highlights", "shadows",
        "contrast", "temperature", "tint", "saturation", "vibrance",
        "grayscale", "clarity", "sharpness", "blur", "fade", "vignette",
    )
    if all(p[k] == DEFAULTS[k] for k in tone_keys):
        # Avoid a full-frame copy when the input is already contiguous.
        # Crop/rotate/flip views are still made contiguous when required.
        return np.ascontiguousarray(out)

    x = out.astype(np.float32) / 255.0

    if p["exposure"]:
        x = np.power(np.power(np.clip(x, 0, 1), 2.2) * (2.0 ** p["exposure"]), 1.0 / 2.2)
    if p["dehaze"] > 0:
        x = _dehaze(np.clip(x, 0, 1), p["dehaze"] / 100.0)
    if p["brightness"]:
        x = x + (p["brightness"] / 100.0) * 0.4
    if p["gamma"] != 1.0:
        x = np.power(np.clip(x, 0, 1), 1.0 / p["gamma"])

    if p["highlights"] or p["shadows"]:
        lum = _luma(np.clip(x, 0, 1))
        if p["highlights"]:
            x = x + (p["highlights"] / 100.0) * 0.35 * _smoothstep(lum, 0.45, 1.0)[:, :, None]
        if p["shadows"]:
            x = x + (p["shadows"] / 100.0) * 0.35 * (1.0 - _smoothstep(lum, 0.0, 0.55))[:, :, None]

    if p["contrast"]:
        x = (x - 0.5) * (1.0 + p["contrast"] / 100.0) + 0.5

    if p["temperature"] or p["tint"]:
        t, g = p["temperature"] / 100.0, p["tint"] / 100.0
        x = x * np.array(
            [(1 + 0.22 * t) * (1 + 0.06 * g), 1 - 0.10 * g, (1 - 0.22 * t) * (1 + 0.06 * g)],
            np.float32,
        )

    if p["saturation"] or p["vibrance"]:
        x = np.clip(x, 0, 1)
        if p["saturation"]:
            lum = _luma(x)[:, :, None]
            x = lum + (x - lum) * (1.0 + p["saturation"] / 100.0)
        if p["vibrance"]:
            x = np.clip(x, 0, 1)
            lum = _luma(x)[:, :, None]
            s = (x.max(axis=2) - x.min(axis=2))[:, :, None]
            x = lum + (x - lum) * (1.0 + (p["vibrance"] / 100.0) * (1.0 - s))

    if p["grayscale"]:
        x = np.clip(x, 0, 1)
        lum = _luma(x)[:, :, None]
        x = np.repeat(lum, 3, axis=2)

    if p["clarity"] or p["sharpness"]:
        x = np.clip(x, 0, 1)
        size = max(h, w)
        lum = _luma(x)
        if p["clarity"]:
            blur = cv2.GaussianBlur(lum, (0, 0), 0.012 * size + 1.0)
            mid = 1.0 - (2.0 * np.abs(lum - 0.5)) ** 2
            x = x + ((p["clarity"] / 100.0) * 0.9 * (lum - blur) * mid)[:, :, None]
            lum = _luma(np.clip(x, 0, 1))
        if p["sharpness"]:
            blur = cv2.GaussianBlur(lum, (0, 0), max(0.6, size / 1000.0))
            d = lum - blur
            d = np.sign(d) * np.maximum(np.abs(d) - 0.004, 0.0)
            x = x + ((p["sharpness"] / 100.0) * 2.0 * d)[:, :, None]

    if p["blur"] > 0:
        x = np.clip(x, 0, 1)
        sigma = float(p["blur"]) * 0.65
        x = cv2.GaussianBlur(x, (0, 0), sigmaX=sigma, sigmaY=sigma)

    if p["fade"]:
        f = p["fade"] / 100.0
        lift = 0.18 * f
        x = np.clip(x, 0, 1) * (1.0 - lift) + lift
        x = (x - 0.5) * (1.0 - 0.15 * f) + 0.5

    if p["vignette"]:
        ys = ((np.arange(h, dtype=np.float32) - h / 2.0) / (h / 2.0))[:, None]
        xs = ((np.arange(w, dtype=np.float32) - w / 2.0) / (w / 2.0))[None, :]
        m = _smoothstep(np.sqrt(xs * xs + ys * ys) / 1.4142, 0.35, 1.0)[:, :, None]
        v = p["vignette"] / 100.0
        x = np.clip(x, 0, 1)
        x = x * (1.0 - 0.85 * v * m) if v > 0 else x + (-v) * 0.6 * m * (1.0 - x)

    return np.clip(x * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _feather_subject_mask(mask: np.ndarray, feather: int) -> np.ndarray:
    """Apply adjustable edge feathering to a reusable unfeathered subject mask."""
    feather = max(0, int(feather))
    if feather == 0:
        return mask
    sigma = float(feather) * 0.65
    softened = cv2.GaussianBlur(mask, (0, 0), sigmaX=sigma, sigmaY=sigma)
    return np.clip(softened, 0.0, 1.0).astype(np.float32)


def _get_cached_mask(rgb_geom: np.ndarray, params: dict, feather: int, tag: str = "prev"):
    ss = st.session_state
    cache = ss.setdefault("ps_seg_cache", {})
    # Segmentation is independent of the UI feather slider. Cache the base mask
    # once, then apply the inexpensive Gaussian edge feather for each setting.
    key = (
        tag,
        ss.get("ps_src_id"),
        bool(ss.get("ps_ai_applied")),
        rgb_geom.shape,
        int(params["rotate"]) % 360,
        bool(params["flip_h"]),
        bool(params["flip_v"]),
        int(params["crop_top"]),
        int(params["crop_bottom"]),
        int(params["crop_left"]),
        int(params["crop_right"]),
    )
    if key in cache:
        base_mask = cache[key]
    else:
        base_mask = segmentation_engine.predict_subject_mask(rgb_geom, edge_feather=0)
        # Full-resolution float masks are large. Keep only one bounded preview mask.
        _cache_small_array(cache, key, base_mask)
    return _feather_subject_mask(base_mask, feather)


def apply_studio_pipeline(rgb_base: np.ndarray, params: dict, tag: str = "prev"):
    ss = st.session_state
    cache = ss.setdefault("ps_cache", {})
    arr = apply_adjustments(rgb_base, params, cache=cache, cache_tag=tag)

    # Do not run U2-Net when background blur is enabled at zero intensity.
    # Background removal still requires segmentation regardless of blur settings.
    needs_segmentation = bool(params.get("bg_rem_on")) or (
        bool(params.get("bg_blur_on"))
        and int(params.get("bg_blur_amount", 0)) > 0
    )
    if needs_segmentation:
        try:
            feather = (
                int(params.get("bg_rem_feather", 3))
                if params.get("bg_rem_on")
                else int(params.get("bg_blur_feather", 3))
            )
            mask = _get_cached_mask(arr, params, feather=feather, tag=tag)

            if params.get("bg_blur_on") and int(params.get("bg_blur_amount", 0)) > 0:
                arr = segmentation_engine.apply_background_blur(
                    arr,
                    mask,
                    blur_intensity=int(params["bg_blur_amount"]),
                    depth_warmth=int(params.get("bg_blur_warmth", 0)),
                )

            if params.get("bg_rem_on"):
                bg_choice = ss.get("ps_bg_choice", "Transparent (PNG)")
                custom_col = ss.get("ps_bg_hex", "#FFFFFF")
                custom_bg = ss.get("ps_bg_custom_arr")
                arr = segmentation_engine.apply_background_replace(
                    arr,
                    mask,
                    bg_choice=bg_choice,
                    custom_color=custom_col,
                    custom_bg_rgb=custom_bg,
                    scale_pct=int(params.get("bg_rem_scale", 100)),
                    offset_x=int(params.get("bg_rem_x", 0)),
                    offset_y=int(params.get("bg_rem_y", 0)),
                )
            ss["ps_seg_error"] = None
        except Exception as exc:
            ss["ps_seg_error"] = str(exc)

    return arr




def _clear_preview_caches(state):
    """Release cached preview and measurement results when their source is replaced."""
    state.pop("ps_preview_cache", None)
    state.pop("ps_measurement_cache", None)



def _cached_studio_preview(state, base_image, params, tag="prev"):
    """Keep one bounded Pro Studio preview result for unchanged inputs."""
    signature = json.dumps(
        {
            "source_id": state.get("ps_src_id"),
            "base_object": id(base_image),
            "base_shape": tuple(base_image.shape),
            "base_dtype": str(base_image.dtype),
            "ai_applied": bool(state.get("ps_ai_applied")),
            "params": params,
            "background_choice": state.get("ps_bg_choice"),
            "background_color": state.get("ps_bg_hex"),
            "custom_background": state.get("ps_bg_custom_sig"),
            "tag": tag,
        },
        sort_keys=True,
        default=str,
    )
    cached = state.get("ps_preview_cache")
    if isinstance(cached, dict) and cached.get("signature") == signature:
        return cached["image"]

    # Drop the previous preview before computing a new one, keeping only one
    # preview-sized result in session state.
    state.pop("ps_preview_cache", None)
    result = apply_studio_pipeline(base_image, params, tag=tag)
    state["ps_preview_cache"] = {"signature": signature, "image": result}
    return result

def suggest_params(info):
    p = dict(DEFAULTS)
    factor = (118.0 / max(info["brightness"], 15.0)) ** 0.75
    p["exposure"] = round(float(np.clip(2.2 * math.log2(factor), -1.5, 2.0)), 2)
    p["contrast"] = int(np.clip((150.0 - info["contrast_range"]) / 2.0, 8, 35)) if info["low_contrast"] else 8
    p["shadows"] = 45 if info["dark"] else 15
    p["highlights"] = -35 if info["blown"] else 10
    p["saturation"] = 10
    p["vibrance"] = 45 if info["dull"] else 20
    p["sharpness"] = int(35 + 45 * info["blur_need"])
    p["clarity"] = int(20 + 30 * info["blur_need"])
    p["noise"] = int(np.clip((info["noise"] - 2.0) / 6.0, 0, 1) * 70)
    return p


def measure(rgb):
    if rgb.shape[2] == 4:
        rgb = rgb[:, :, :3]
    h, w = rgb.shape[:2]
    lum = _luma(rgb.astype(np.float32) / 255.0) * 255.0
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    r = 800.0 / max(h, w)
    g_small = cv2.resize(gray, None, fx=r, fy=r, interpolation=cv2.INTER_AREA) if r < 1 else gray
    p1, p99 = np.percentile(lum, (1, 99))
    return {
        "Brightness (0-255)": float(lum.mean()),
        "Contrast (p99 - p1)": float(p99 - p1),
        "Saturation (0-255)": float(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 1].mean()),
        "Sharpness (Laplacian)": float(cv2.Laplacian(g_small, cv2.CV_64F).var()),
        "Noise estimate": float(_noise_sigma(gray)),
        "Underexposed %": float((lum < 40).mean() * 100),
        "Overexposed %": float((lum > 215).mean() * 100),
    }



def _cached_measurement(state, image, signature):
    """Reuse preview measurements until the source or edit settings change."""
    cached = state.get("ps_measurement_cache")
    if isinstance(cached, dict) and cached.get("signature") == signature:
        return cached["value"]

    value = measure(image)
    state["ps_measurement_cache"] = {
        "signature": signature,
        "value": value,
    }
    return value

def encode(arr, fmt, quality=95):
    has_alpha = arr.ndim == 3 and arr.shape[2] == 4
    fmt = fmt.upper()
    if has_alpha and fmt != "PNG":
        fmt = "PNG"
    im = Image.fromarray(arr, mode="RGBA" if has_alpha else "RGB")
    buf = io.BytesIO()
    if fmt == "PNG":
        im.save(buf, "PNG", compress_level=1)
    elif fmt == "JPEG":
        im.convert("RGB").save(buf, "JPEG", quality=int(quality), subsampling=0)
    elif fmt == "WEBP":
        im.convert("RGB").save(buf, "WEBP", quality=int(quality), method=4)
    else:
        raise ValueError("Unsupported format")
    return buf.getvalue()

def image_download_factory(arr, fmt, quality=95):
    """Encode a Pro Studio export only when its download is requested."""
    def make_download():
        return encode(arr, fmt, quality)
    return make_download


# ----------------------------------------------------------------------
# State / Undo / Redo / Reset helpers
# ----------------------------------------------------------------------
def _coerce(key, value):
    _, _, lo, hi, default, _, _ = META[key]
    if isinstance(default, bool):
        return bool(value)
    try:
        v = float(value)
    except (TypeError, ValueError):
        v = float(default)
    v = min(max(v, lo), hi)
    if key == "rotate":
        return int(round(v / 90.0) * 90) % 360
    return float(round(v, 3)) if isinstance(default, float) else int(round(v))


def _saved_params(state):
    """Return durable edit settings that survive conditional widget unmounts."""
    saved = state.get("ps_saved_params")
    if not isinstance(saved, dict):
        saved = dict(DEFAULTS)
        state["ps_saved_params"] = saved
    else:
        for key, value in DEFAULTS.items():
            saved.setdefault(key, value)
    return saved


def _persist_param_value(state, key, value):
    """Persist one control value independently of its Streamlit widget key."""
    if key not in DEFAULTS:
        raise KeyError(f"Unknown Pro Studio parameter: {key}")
    _saved_params(state)[key] = _coerce(key, value)


def _persist_param(key):
    state = st.session_state
    _persist_param_value(state, key, state.get("ps_" + key, DEFAULTS[key]))


def _set_param_values(state, params):
    """Synchronize widget keys and durable values from one parameter snapshot."""
    _clear_preview_caches(state)
    saved = _saved_params(state)
    for key in DEFAULTS:
        value = _coerce(key, params.get(key, DEFAULTS[key]))
        state["ps_" + key] = value
        saved[key] = value


def _set_params(params):
    _set_param_values(st.session_state, params)


def _params_from_state(state):
    """Read the durable parameter store, never transient widget keys."""
    saved = _saved_params(state)
    return {k: _coerce(k, saved.get(k, DEFAULTS[k])) for k in DEFAULTS}


def _save_tool_widget_values(state, keys):
    """Commit the currently visible tool controls before their widgets unmount."""
    saved = _saved_params(state)
    for key in keys:
        widget_key = "ps_" + key
        if widget_key in state:
            saved[key] = _coerce(key, state[widget_key])


def current_params():
    # Widget keys are temporary: Streamlit may delete them when a tool panel
    # is hidden. The saved dictionary is the single source of truth.
    return _params_from_state(st.session_state)


def _track_history(params):
    ss = st.session_state
    last = ss.get("ps_last")
    if last is None:
        ss["ps_last"] = dict(params)
        return
    if params != last:
        undo = ss.setdefault("ps_undo", [])
        undo.append(dict(last))
        del undo[:-60]
        ss["ps_redo"] = []
        ss["ps_last"] = dict(params)


def _undo():
    ss = st.session_state
    if not ss.get("ps_undo"):
        return
    ss.setdefault("ps_redo", []).append(dict(ss.get("ps_last", DEFAULTS)))
    prev = ss["ps_undo"].pop()
    _set_params(prev)
    ss["ps_last"] = dict(prev)


def _redo():
    ss = st.session_state
    if not ss.get("ps_redo"):
        return
    ss.setdefault("ps_undo", []).append(dict(ss.get("ps_last", DEFAULTS)))
    nxt = ss["ps_redo"].pop()
    _set_params(nxt)
    ss["ps_last"] = dict(nxt)


def _reset_param_values(state, keys):
    """Reset only the selected tool values in both state stores."""
    _clear_preview_caches(state)
    saved = _saved_params(state)
    for key in keys:
        if key not in DEFAULTS:
            raise KeyError(f"Unknown Pro Studio parameter: {key}")
        state["ps_" + key] = DEFAULTS[key]
        saved[key] = DEFAULTS[key]


def _reset_keys(keys):
    _reset_param_values(st.session_state, keys)


def _reset_all():
    ss = st.session_state
    _set_params(DEFAULTS)
    if ss.get("ps_ai_applied"):
        ss["ps_ai_applied"] = False
        ss["ps_ai_meta"] = None
        ss["ps_ai_note"] = None
        ss["ps_base_full"] = ss.get("ps_orig")
        if ss.get("ps_orig") is not None:
            prev = _make_preview_image(ss["ps_orig"])
            ss["ps_prev_arr"] = np.array(prev)
    ss["ps_export"] = None
    _clear_preview_caches(ss)
    ss["ps_cache"] = {}
    ss["ps_seg_cache"] = {}
    ss["ps_seg_error"] = None


def _smart_auto():
    info = st.session_state.get("ps_info")
    if info:
        _set_params(suggest_params(info))


def _load_json():
    f = st.session_state.get("ps_json")
    if f is None:
        return
    try:
        data = json.loads(f.getvalue().decode("utf-8"))
        if isinstance(data, dict):
            _set_params({k: data[k] for k in DEFAULTS if k in data})
    except Exception:
        st.session_state["ps_json_error"] = True


def _uploaded_content_signature(prefix, uploaded):
    """Identify an upload by its bytes, not only its filename and size."""
    digest = hashlib.sha256(uploaded.getbuffer()).hexdigest()
    return f"{prefix}:{uploaded.name}:{uploaded.size}:{digest}"

def _clear_custom_background_state(state):
    """Release a removed or unreadable custom background upload."""
    state["ps_bg_custom_arr"] = None
    state["ps_bg_custom_sig"] = None


def _set_source(img, name, sig):
    ss = st.session_state
    _clear_preview_caches(ss)
    rgb_img = img.convert("RGB")
    ss["ps_orig"] = rgb_img
    ss["ps_base_full"] = rgb_img
    ss["ps_ai_applied"] = False
    ss["ps_ai_meta"] = None
    ss["ps_ai_note"] = None
    prev = _make_preview_image(rgb_img)
    ss["ps_prev_arr"] = np.array(prev)
    ss["ps_name"] = name
    ss["ps_src_id"] = sig
    _set_params(DEFAULTS)
    ss["ps_last"] = dict(DEFAULTS)
    ss["ps_undo"], ss["ps_redo"] = [], []
    ss["ps_export"] = None
    ss["ps_cache"] = {}
    ss["ps_seg_cache"] = {}
    ss["ps_seg_error"] = None
    ss["ps_active_tool"] = None
    try:
        ss["ps_info"] = analyze_image(prev)
    except Exception:
        ss["ps_info"] = None
    try:
        ss["ps_m0"] = measure(ss["ps_prev_arr"])
    except Exception:
        ss["ps_m0"] = None


def _clear_source():
    ss = st.session_state
    _clear_preview_caches(ss)
    for k in (
        "ps_orig", "ps_base_full", "ps_prev_arr", "ps_name", "ps_src_id",
        "ps_info", "ps_m0", "ps_export", "ps_cache", "ps_seg_cache",
        "ps_ai_meta", "ps_ai_note", "ps_seg_error",
    ):
        ss[k] = None
    ss["ps_ai_applied"] = False
    ss["ps_active_tool"] = None


def _render_tool_control(key):
    _, label, lo, hi, default, step, help_txt = META[key]
    state = st.session_state
    wkey = "ps_" + key
    saved = _saved_params(state)
    # Streamlit removes widget state when a conditional tool panel is hidden.
    # Restore its last value from durable Pro Studio state before recreating it.
    if wkey not in state:
        state[wkey] = saved.get(key, default)
    callback = _persist_param
    callback_args = (key,)
    if isinstance(default, bool):
        st.toggle(label, key=wkey, help=help_txt, on_change=callback, args=callback_args)
    elif key == "rotate":
        st.select_slider(
            label, options=[0, 90, 180, 270], key=wkey, help=help_txt,
            on_change=callback, args=callback_args,
        )
    else:
        st.slider(
            label, min_value=lo, max_value=hi, step=step, key=wkey,
            help=help_txt, on_change=callback, args=callback_args,
        )


def _tool_modified(keys):
    saved = _saved_params(st.session_state)
    return any(_coerce(k, saved.get(k, DEFAULTS[k])) != DEFAULTS[k] for k in keys)


def _ai_scale_factor(label, w, h):
    if label in ("Original Resolution", "Original resolution restoration"):
        return 1.0
    if label in ("2x Upscaling", "2x AI Upscale"):
        s = 2.0
    elif label in ("4x Upscaling", "4x AI Upscale"):
        s = 4.0
    else:
        s = config.UHD_SIDE / float(max(w, h))
    return max(1.0, min(s, config.MAX_OUTPUT_SIDE / float(max(w, h))))


def _run_studio_ai(scale_label, model_name, use_deblur, use_gfpgan, gfp_strength):
    ss = st.session_state
    src_pil = ss["ps_orig"]
    w, h = src_pil.size
    sc = _ai_scale_factor(scale_label, w, h)
    bgr = np.array(src_pil)[:, :, ::-1].copy()

    ss["ps_ai_cancel"] = False
    prog_bar = st.progress(0.0, text=f"Initializing {model_name}...")
    status_box = st.empty()

    def on_progress(frac, done, total):
        prog_bar.progress(min(1.0, frac), text=f"Processing Real-ESRGAN tile {done}/{total}...")

    def on_cancel():
        return bool(ss.get("ps_ai_cancel", False))

    try:
        out_bgr, meta = ml_engine.ml_upscale_detailed(
            bgr,
            scale=sc,
            model_name=model_name,
            face_restore=use_gfpgan,
            face_strength=gfp_strength / 100.0,
            deblur=use_deblur,
            progress=on_progress,
            cancel_check=on_cancel,
        )
        prog_bar.progress(1.0, text="AI Ultra Restore complete!")
        out_pil = Image.fromarray(np.clip(out_bgr, 0, 255).astype(np.uint8)[:, :, ::-1])
        _clear_preview_caches(ss)
        ss["ps_base_full"] = out_pil
        ss["ps_ai_applied"] = True
        ss["ps_ai_meta"] = meta
        prev = _make_preview_image(out_pil)
        ss["ps_prev_arr"] = np.array(prev)
        ss["ps_cache"] = {}
        ss["ps_seg_cache"] = {}
        ss["ps_export"] = None
        notes = [n for n in (meta.get("deblur_note"), meta.get("gfpgan_note")) if n]
        ss["ps_ai_note"] = " | ".join(notes) if notes else None
        return True
    except InterruptedError:
        prog_bar.empty()
        status_box.warning("AI Ultra Restore cancelled.")
        return False
    except Exception as exc:
        prog_bar.empty()
        status_box.error(f"AI Ultra Restore error: {exc}")
        return False


# ----------------------------------------------------------------------
# Pro Studio Workspace
# ----------------------------------------------------------------------
HEADER_HTML = (
    '<div class="nx-card"><h3>🎨 NEXORA Pro Studio</h3>'
    '<span style="color:#9db4de">Non-destructive photo workspace. Select a tool on the right to adjust '
    'only its controls, separate backgrounds with AI, or run Real-ESRGAN + NAFNet restoration.</span></div>'
)


def _studio(viewer_builder=None):
    ss = st.session_state
    base_prev = ss["ps_prev_arr"]
    base_full = ss["ps_base_full"]
    orig_full = ss["ps_orig"]

    for k in DEFAULTS:
        ss.setdefault("ps_" + k, DEFAULTS[k])
    ss.setdefault("ps_fmt", "PNG")
    ss.setdefault("ps_q", 95)
    ss.setdefault("ps_view_mode", "Live Preview")
    ss.setdefault("ps_active_tool", None)
    ss.setdefault("ps_tools_menu_open", True)
    ss.setdefault("ps_bg_choice", "Transparent (PNG)")
    ss.setdefault("ps_bg_hex", "#FFFFFF")

    # Commit the currently visible tool controls before preview/export is built.
    # This prevents a conditional Streamlit panel from losing its latest values
    # when the user switches tools or downloads without pressing Apply first.
    active_before_render = ss.get("ps_active_tool")
    if active_before_render:
        active_keys = next(
            (keys for tool_id, _, keys in TOOLS if tool_id == active_before_render),
            (),
        )
        _save_tool_widget_values(ss, active_keys)

    params = current_params()
    _track_history(params)
    edited_prev = _cached_studio_preview(ss, base_prev, params, tag="prev")

    fw0, fh0 = base_full.size
    cy0 = int(round(fh0 * params["crop_top"] / 100.0))
    cy1 = fh0 - int(round(fh0 * params["crop_bottom"] / 100.0))
    cx0 = int(round(fw0 * params["crop_left"] / 100.0))
    cx1 = fw0 - int(round(fw0 * params["crop_right"] / 100.0))
    out_w = max(16, cx1 - cx0) if (cx1 - cx0 >= 16 and cy1 - cy0 >= 16) else fw0
    out_h = max(16, cy1 - cy0) if (cx1 - cx0 >= 16 and cy1 - cy0 >= 16) else fh0
    if int(params["rotate"]) % 180 == 90:
        out_w, out_h = out_h, out_w

    t1, t2, t3, t4 = st.columns(4)
    t1.button("↶ Undo", key="ps_b_undo", on_click=_undo, disabled=not ss.get("ps_undo"), use_container_width=True)
    t2.button("↷ Redo", key="ps_b_redo", on_click=_redo, disabled=not ss.get("ps_redo"), use_container_width=True)
    t3.button("🔄 Reset Image", key="ps_b_reset", on_click=_reset_all, use_container_width=True)
    t4.button("✨ Smart Auto", key="ps_b_auto", on_click=_smart_auto, disabled=not ss.get("ps_info"), use_container_width=True)

    left, right = st.columns([1.35, 1.0], gap="large")

    # ==================================================================
    # LEFT COLUMN – IMAGE PREVIEW, COMPARE, ZOOM, FULLSCREEN & DIRECT DOWNLOAD
    # ==================================================================
    with left:
        st.caption(
            f"**Original:** {orig_full.width} × {orig_full.height}px  •  "
            f"**Current Output:** {out_w} × {out_h}px"
            + ("  •  🤖 AI Base Active" if ss.get("ps_ai_applied") else "")
        )
        if ss.get("ps_seg_error"):
            st.error(f"Background segmentation error: {ss['ps_seg_error']}")

        view_mode = st.radio(
            "Preview mode",
            ["Live Preview", "Side-by-Side", "Zoom & Compare (Fullscreen)"],
            horizontal=True,
            key="ps_view_mode",
        )

        if view_mode == "Live Preview":
            st.image(
                edited_prev,
                caption="Live Preview (download buttons below export at full resolution)",
                use_container_width=True,
            )
        elif view_mode == "Side-by-Side":
            c_a, c_b = st.columns(2)
            c_a.image(orig_full, caption=f"Original ({orig_full.width}×{orig_full.height})", use_container_width=True)
            c_b.image(edited_prev, caption=f"Edited ({out_w}×{out_h})", use_container_width=True)
        else:
            if viewer_builder is not None:
                with st.spinner("Rendering full-resolution comparison viewer..."):
                    full_arr = apply_studio_pipeline(np.array(base_full), params, tag="full")
                    full_pil = Image.fromarray(full_arr[:, :, :3] if full_arr.shape[2] == 4 else full_arr)
                    orig_cmp = orig_full
                    if orig_cmp.size != full_pil.size:
                        orig_cmp = orig_cmp.resize(full_pil.size, Image.LANCZOS)
                    html, height = viewer_builder(orig_cmp, full_pil)
                components.html(html, height=height)

        # Direct Full-Resolution Download (NO 'Prepare Full Export' button required)
        st.markdown("#### 💾 Download Edited Image")
        transparent_active = bool(params.get("bg_rem_on")) and ss.get("ps_bg_choice") == "Transparent (PNG)"
        e1, e2 = st.columns([1, 1])
        fmt = e1.selectbox(
            "Format",
            ["PNG"] if transparent_active else list(FORMATS.keys()),
            key="ps_fmt",
        )
        quality = e2.slider("Quality", 60, 100, key="ps_q", disabled=(fmt == "PNG"))
        sig = json.dumps(
            [
                params, fmt, int(quality), ss.get("ps_src_id"),
                bool(ss.get("ps_ai_applied")), (out_w, out_h),
                ss.get("ps_bg_choice"), ss.get("ps_bg_hex"), ss.get("ps_bg_custom_sig"),
            ],
            sort_keys=True,
        )

        exp = ss.get("ps_export")
        if not exp or exp.get("sig") != sig:
            try:
                full_arr = apply_studio_pipeline(np.array(base_full), params, tag="full")
                out_fmt = "PNG" if (full_arr.ndim == 3 and full_arr.shape[2] == 4) else fmt
                ext, mime = FORMATS[out_fmt]
                stem = Path(ss.get("ps_name") or "photo").stem
                exp = {
                    "sig": sig,
                    "fmt": out_fmt,
                    "array": full_arr,
                    "mime": mime,
                    "name": f"{stem}_pro_studio.{ext}",
                    "size": (full_arr.shape[1], full_arr.shape[0]),
                    "has_jpeg": not (full_arr.ndim == 3 and full_arr.shape[2] == 4 or out_fmt == "JPEG"),
                    "jpg_name": f"{stem}_pro_studio.jpg",
                }
                ss["ps_export"] = exp
            except Exception as exc:
                exp = None
                st.error(f"Could not prepare download: {exc}")

        if exp:
            if exp.get("has_jpeg"):
                d1, d2 = st.columns(2)
                d1.download_button(
                    f"⬇️ Download {exp['fmt']} ({exp['size'][0]}×{exp['size'][1]})",
                    data=image_download_factory(exp["array"], exp["fmt"], quality),
                    file_name=exp["name"],
                    mime=exp["mime"],
                    type="primary",
                    use_container_width=True,
                    key="ps_dl_main",
                )
                d2.download_button(
                    f"⬇️ Download JPEG ({exp['size'][0]}×{exp['size'][1]})",
                    data=image_download_factory(exp["array"], "JPEG", 94),
                    file_name=exp["jpg_name"],
                    mime="image/jpeg",
                    use_container_width=True,
                    key="ps_dl_jpg",
                )
            else:
                st.download_button(
                    f"⬇️ Download {exp['fmt']} ({exp['size'][0]} × {exp['size'][1]})",
                    data=image_download_factory(exp["array"], exp["fmt"], quality),
                    file_name=exp["name"],
                    mime=exp["mime"],
                    type="primary",
                    use_container_width=True,
                    key="ps_dl_main",
                )

        with st.expander("📊 Real Image Measurements (Original → Edited)"):
            m0 = ss.get("ps_m0")
            if m0:
                measurement_sig = json.dumps(
                    [
                        params,
                        ss.get("ps_src_id"),
                        bool(ss.get("ps_ai_applied")),
                        ss.get("ps_bg_choice"),
                        ss.get("ps_bg_hex"),
                        ss.get("ps_bg_custom_sig"),
                    ],
                    sort_keys=True,
                )
                m1 = _cached_measurement(ss, edited_prev, measurement_sig)
                df = pd.DataFrame(
                    {
                        "Metric": list(m0.keys()),
                        "Original": [round(m0[k], 2) for k in m0],
                        "Edited": [round(m1[k], 2) for k in m0],
                    }
                )
                st.dataframe(df, use_container_width=True, hide_index=True)

    # ==================================================================
    # RIGHT COLUMN – TOOLS PANEL (Single-active-tool accordion)
    # ==================================================================
    with right:
        active = ss.get("ps_active_tool")
        menu_open = bool(ss.get("ps_tools_menu_open", True))

        if st.button("🛠️ All Tools" if active is not None else "🛠️ Tools", key="ps_tools_menu_button", use_container_width=True):
            if active is not None:
                active_keys = next(
                    (keys for tool_id, _, keys in TOOLS if tool_id == active),
                    (),
                )
                _save_tool_widget_values(ss, active_keys)
            ss["ps_active_tool"] = None
            ss["ps_tools_menu_open"] = True
            st.rerun()

        if menu_open:
            modified_labels = [
                label for tool_id, label, keys in TOOLS
                if (
                    bool(ss.get("ps_ai_applied"))
                    if tool_id == "ai_restore"
                    else _tool_modified(keys)
                )
            ]
            if modified_labels:
                st.success(f"{len(modified_labels)} tool(s) applied — edits are cumulative and included in export.")
                st.caption("Applied: " + " · ".join(modified_labels))
            else:
                st.caption("Choose tools to build your edit. Every applied change is retained in the final image.")

            # A fixed-height container makes the complete tool library scrollable
            # without pushing the image preview off-screen.
            with st.container(height=560, border=True):
                for tool_id, tool_label, tool_keys in TOOLS:
                    modified = (
                        bool(ss.get("ps_ai_applied"))
                        if tool_id == "ai_restore"
                        else _tool_modified(tool_keys)
                    )
                    badge = "  ✓ Applied" if modified else ""
                    if st.button(
                        f"{tool_label}{badge}",
                        key=f"ps_btn_tool_{tool_id}",
                        use_container_width=True,
                    ):
                        ss["ps_active_tool"] = tool_id
                        ss["ps_tools_menu_open"] = False
                        st.rerun()

        for tool_id, tool_label, tool_keys in TOOLS:
            is_open = active == tool_id
            if is_open:
                with st.container(border=True):
                    if tool_id == "bg_blur":
                        seg_info = segmentation_engine.seg_status()
                        if not seg_info["available"]:
                            st.error(seg_info["error"])
                        else:
                            st.caption("AI Segmentation: **U2-Net Portable (ONNX)** — keeps person/subject sharp.")
                            if seg_info.get("note"):
                                st.caption(seg_info["note"])
                            for k in tool_keys:
                                _render_tool_control(k)

                    elif tool_id == "bg_remover":
                        seg_info = segmentation_engine.seg_status()
                        if not seg_info["available"]:
                            st.error(seg_info["error"])
                        else:
                            st.caption("AI Cutout: **U2-Net Portable (ONNX)** — supports transparent PNG & custom backgrounds.")
                            if seg_info.get("note"):
                                st.caption(seg_info["note"])
                            _render_tool_control("bg_rem_on")
                            bg_choice = st.selectbox("Replacement Background", BG_CHOICE_OPTIONS, key="ps_bg_choice")
                            if bg_choice == "Custom Color":
                                st.color_picker("Pick background color", key="ps_bg_hex")
                            elif bg_choice == "Custom Uploaded Image":
                                cbg = st.file_uploader("Upload replacement background image", type=None, key="ps_bg_upload")
                                if cbg is not None:
                                    csig = _uploaded_content_signature("bg", cbg)
                                    if csig != ss.get("ps_bg_custom_sig"):
                                        try:
                                            bg_im = ImageOps.exif_transpose(Image.open(cbg)).convert("RGB")
                                            bg_im.thumbnail((config.UHD_SIDE, config.UHD_SIDE), Image.LANCZOS)
                                            ss["ps_bg_custom_arr"] = np.array(bg_im)
                                            ss["ps_bg_custom_sig"] = csig
                                        except Exception as exc:
                                            _clear_custom_background_state(ss)
                                            st.error(f"Could not read background image: {exc}")
                                else:
                                    # Do not keep applying a previous background after its upload is removed.
                                    _clear_custom_background_state(ss)
                            for k in ("bg_rem_feather", "bg_rem_scale", "bg_rem_x", "bg_rem_y"):
                                _render_tool_control(k)

                    elif tool_id == "ai_restore":
                        info_ai = ml_engine.ai_status(ss.get("ps_ai_model"))
                        if not info_ai["available"]:
                            st.error(info_ai["error"])
                        else:
                            st.caption(f"Engine: **Real-ESRGAN ONNX** • Device: **{info_ai['device']}**")
                            ai_model = st.selectbox("Real-ESRGAN Model", list(ml_engine.MODELS.keys()), key="ps_ai_model")
                            ai_scale = st.selectbox("Resolution Mode", config.STUDIO_AI_SCALES, key="ps_ai_scale")

                            deb_ready = ml_engine.deblur_ready()
                            use_deblur = st.toggle(
                                "AI Deblurring (NAFNet ONNX)",
                                value=False,
                                key="ps_ai_deblur",
                                help="Removes motion blur & JPEG blocking before upscaling.",
                            )
                            if use_deblur and not deb_ready:
                                st.warning("NAFNet model (~92 MB) not cached yet.")
                                if st.button("⬇️ Download NAFNet (~92 MB)", key="ps_dl_nafnet"):
                                    with st.spinner("Downloading deblurring_nafnet_2025may.onnx..."):
                                        try:
                                            ml_engine.download_deblur_model()
                                            st.rerun()
                                        except Exception as exc:
                                            st.error(str(exc))

                            gfp_ready = ml_engine.gfpgan_ready()
                            use_gfp = st.toggle(
                                "Optional Portrait Face Care (GFPGAN)",
                                value=False,
                                key="ps_ai_gfpgan",
                                help="Optional facial reconstruction. It may alter facial features, skin texture or identity; leave OFF for strict face preservation.",
                            )
                            st.caption("Strict face preservation: keep this option OFF. Super-resolution can run without face reconstruction.")
                            gfp_strength = st.slider(
                                "GFPGAN Restoration Strength",
                                20,
                                90,
                                70,
                                key="ps_ai_gfp_str",
                                disabled=not use_gfp,
                            )
                            if use_gfp and not gfp_ready:
                                st.warning("GFPGANv1.4.onnx (~340 MB) is not downloaded yet.")
                                if st.button("⬇️ Download GFPGAN (~340 MB)", key="ps_dl_gfp_studio"):
                                    with st.spinner("Downloading GFPGANv1.4.onnx..."):
                                        try:
                                            ml_engine.download_gfpgan_model()
                                            st.rerun()
                                        except Exception as exc:
                                            st.error(str(exc))

                            if info_ai.get("note"):
                                st.caption(info_ai["note"])

                            c_run, c_rst = st.columns(2)
                            if c_run.button("🚀 Apply AI Ultra Restore", type="primary", use_container_width=True, key="ps_ai_go"):
                                if _run_studio_ai(
                                    ai_scale,
                                    ai_model,
                                    use_deblur and ml_engine.deblur_ready(),
                                    use_gfp and ml_engine.gfpgan_ready(),
                                    gfp_strength,
                                ):
                                    st.rerun()
                            if c_rst.button("↺ Reset AI", use_container_width=True, key="ps_ai_rst", disabled=not ss.get("ps_ai_applied")):
                                ss["ps_ai_applied"] = False
                                ss["ps_ai_meta"] = None
                                ss["ps_ai_note"] = None
                                ss["ps_base_full"] = ss["ps_orig"]
                                prev = _make_preview_image(ss["ps_orig"])
                                ss["ps_prev_arr"] = np.array(prev)
                                ss["ps_cache"] = {}
                                ss["ps_seg_cache"] = {}
                                ss["ps_export"] = None
                                st.rerun()

                            if ss.get("ps_ai_meta"):
                                m = ss["ps_ai_meta"]
                                st.success(
                                    f"Active: {m['model_file']} • {m['elapsed']:.1f}s • "
                                    f"{m['orig_size'][0]}×{m['orig_size'][1]} → {m['output_size'][0]}×{m['output_size'][1]}"
                                )
                            if ss.get("ps_ai_note"):
                                st.info(ss["ps_ai_note"])
                            st.caption(
                                "AI super-resolution reconstructs plausible textures but cannot guarantee recovery "
                                "of details never captured in the original photo."
                            )
                    else:
                        for k in tool_keys:
                            _render_tool_control(k)

                    if tool_id != "ai_restore":
                        b_rst, b_apply = st.columns(2)
                        b_rst.button(
                            "↺ Reset Tool",
                            key=f"ps_rst_{tool_id}",
                            on_click=_reset_keys,
                            args=(tool_keys,),
                            use_container_width=True,
                        )
                        if b_apply.button(
                            "✔ Apply Changes",
                            key=f"ps_app_{tool_id}",
                            type="primary",
                            use_container_width=True,
                        ):
                            # Save this tool's live widget values before Streamlit
                            # removes its conditional widget keys on the next rerun.
                            _save_tool_widget_values(ss, tool_keys)
                            # Keep the full parameter snapshot; applying another tool
                            # adds to it rather than replacing earlier tool settings.
                            ss["ps_active_tool"] = None
                            ss["ps_tools_menu_open"] = True
                            _clear_preview_caches(ss)
                            ss["ps_export"] = None
                            st.rerun()

        with st.expander("🗂️ Save / Load Studio Presets (.json)"):
            st.download_button(
                "💾 Save Preset (.json)",
                data=json.dumps(params, indent=2),
                file_name="nexora_studio_preset.json",
                mime="application/json",
                key="ps_dl_json",
                use_container_width=True,
            )
            st.file_uploader("Load Preset (.json)", type=["json"], key="ps_json", on_change=_load_json)
            if ss.pop("ps_json_error", False):
                st.warning("Invalid NEXORA preset file.")


def render(viewer_builder=None, load_image=None, enhanced_result=None):
    ss = st.session_state
    st.markdown(HEADER_HTML, unsafe_allow_html=True)

    options = ["Upload a photo"]
    if enhanced_result is not None:
        options.append("Use my enhanced photo")
    if ss.get("ps_source") not in options:
        ss["ps_source"] = options[0]

    choice = st.radio("Photo source", options, horizontal=True, key="ps_source")

    if choice == options[0]:
        up = st.file_uploader("Upload a photo into Pro Studio (PNG, JPG, JPEG, WEBP)", type=None, key="ps_upload")
        if up is None:
            if ss.get("ps_src_id"):
                _clear_source()
        else:
            sig = _uploaded_content_signature("up", up)
            if sig != ss.get("ps_src_id"):
                try:
                    img = load_image(up) if load_image else Image.open(up).convert("RGB")
                    _set_source(img, up.name, sig)
                except Exception as exc:
                    st.error(f"Could not read this image file: {exc}")
                    _clear_source()
    else:
        img = enhanced_result["after"]
        sig = f"enh:{enhanced_result.get('name')}:{img.size}:{enhanced_result.get('secs')}"
        if sig != ss.get("ps_src_id"):
            _set_source(img, enhanced_result.get("name") or "enhanced.jpg", sig)

    if ss.get("ps_prev_arr") is None:
        st.info(
            "📤 Upload a photo above to open Pro Studio, or enhance a photo in the **Enhance** tab "
            "first and select **Use my enhanced photo**."
        )
        return

    _studio(viewer_builder)