"""
NEXORA Smart Image Lab - segmentation_engine.py
AI Foreground/Background Segmentation using U2-Net Portable (u2netp.onnx, ~4.6 MB)
via ONNX Runtime (CPU-optimized) + halo-free OpenCV edge refinement.

Powers two separate Pro Studio tools + Portrait background depth:
  1. Background Blur (subject stays sharp, fast 0.5x matte-aware bokeh on background)
  2. Background Remover & Changer (transparent PNG, solid colors, presets, custom BG, scale/position)
"""
from collections import OrderedDict
import os
import threading
import urllib.request

import cv2
import numpy as np

try:
    import onnxruntime as ort
except Exception:
    ort = None

import config

HF = "https://huggingface.co/"
U2NETP_MODEL = {
    "file": "u2netp.onnx",
    "urls": [
        HF + "edgetools/u2netp/resolve/main/u2netp.onnx",
        HF + "jilijeanlouis/test-u2net/resolve/main/u2netp.onnx",
    ],
    "min_mb": 3.5,
    "size_mb": 4.6,
}

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_lock = threading.RLock()
_sessions = OrderedDict()

SOLID_BG_PRESETS = {
    "Pure White": "#FFFFFF",
    "Studio Black": "#0B0F19",
    "Royal Blue": "#1D4ED8",
    "Sky Blue": "#38BDF8",
    "Studio Gray": "#475569",
    "Deep Navy": "#0A1436",
    "Emerald": "#065F46",
}

GRADIENT_BG_PRESETS = [
    "Studio Blue-Purple Glow",
    "Soft Daylight Bokeh",
    "Warm Sunset Studio",
    "Dark Luxury Vignette",
]


def _model_path():
    return config.MODELS_DIR / U2NETP_MODEL["file"]


def seg_available() -> bool:
    try:
        return ort is not None and len(ort.get_available_providers()) > 0
    except Exception:
        return False


def seg_model_ready() -> bool:
    path = _model_path()
    try:
        return path.exists() and path.stat().st_size >= U2NETP_MODEL["min_mb"] * 1024 * 1024
    except OSError:
        return False


def seg_status() -> dict:
    avail = seg_available()
    ready = seg_model_ready()
    note = None
    error = None
    if not avail:
        error = "ONNX Runtime is not installed. Run: python -m pip install onnxruntime"
    elif not ready:
        note = (
            f"Segmentation model '{U2NETP_MODEL['file']}' (~{U2NETP_MODEL['size_mb']} MB) "
            "downloads automatically once on first use."
        )
    return {
        "available": avail,
        "ready": ready,
        "error": error,
        "note": note,
        "model": U2NETP_MODEL["file"],
    }


def download_seg_model(progress=None):
    dest = _model_path()
    if seg_model_ready():
        return dest

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".download")
    min_bytes = int(U2NETP_MODEL["min_mb"] * 1024 * 1024)
    last_error = None

    for url in U2NETP_MODEL["urls"]:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "NEXORA-Smart-Image-Lab"})
            with urllib.request.urlopen(req, timeout=90) as resp:
                total = int(resp.headers.get("Content-Length") or 0)
                done = 0
                with open(tmp, "wb") as f:
                    while True:
                        chunk = resp.read(256 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
                        done += len(chunk)
                        if progress and total:
                            progress(min(1.0, done / total))

            if tmp.stat().st_size < min_bytes:
                raise RuntimeError("downloaded file is incomplete")
            with open(tmp, "rb") as f:
                head = f.read(300).lower()
                if b"<html" in head or b"<!doctype" in head:
                    raise RuntimeError("received HTML instead of ONNX binary")

            os.replace(tmp, dest)
            if progress:
                progress(1.0)
            return dest
        except Exception as exc:
            last_error = exc
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass

    raise RuntimeError(
        f"Could not download segmentation model {U2NETP_MODEL['file']} ({last_error}). "
        f"Download it from {U2NETP_MODEL['urls'][0]} and place it at: {dest}"
    )


def _get_session():
    if not seg_available():
        raise RuntimeError("ONNX Runtime is not installed.")
    path = str(download_seg_model())
    with _lock:
        if path not in _sessions:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = max(1, min(4, os.cpu_count() or 2))
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            _sessions[path] = ort.InferenceSession(
                path, sess_options=opts, providers=["CPUExecutionProvider"]
            )
        return _sessions[path]


def _normalize_segmentation_input(resized_rgb: np.ndarray) -> np.ndarray:
    """Convert resized uint8 RGB pixels to float32 [0, 1] in one allocation."""
    return np.divide(resized_rgb, 255.0, dtype=np.float32)


def predict_subject_mask(rgb: np.ndarray, edge_feather: int = 3) -> np.ndarray:
    """
    Run U2-Net Portable ONNX segmentation on `rgb` (uint8, HxWx3) and return
    a refined float32 foreground alpha mask in [0.0, 1.0] of shape (H, W).
    """
    if (
        not isinstance(rgb, np.ndarray)
        or rgb.ndim != 3
        or rgb.shape[2] != 3
        or rgb.size == 0
        or rgb.dtype != np.uint8
    ):
        raise ValueError("Expected a non-empty uint8 RGB image array (H, W, 3).")

    h, w = rgb.shape[:2]
    session = _get_session()

    resized = cv2.resize(rgb, (320, 320), interpolation=cv2.INTER_AREA)
    resized = _normalize_segmentation_input(resized)
    norm = (resized - _MEAN) / _STD
    tensor = np.transpose(norm, (2, 0, 1))[None, ...].astype(np.float32)

    inp_name = session.get_inputs()[0].name
    out_name = session.get_outputs()[0].name
    pred = session.run([out_name], {inp_name: tensor})[0][0, 0]

    p_min, p_max = float(pred.min()), float(pred.max())
    if p_max - p_min > 1e-6:
        sal = (pred - p_min) / (p_max - p_min)
    else:
        sal = np.zeros_like(pred, dtype=np.float32)

    mask = cv2.resize(sal, (w, h), interpolation=cv2.INTER_LINEAR)

    bin_m = (mask > 0.45).astype(np.uint8) * 255
    k = max(3, int(0.005 * max(h, w)) | 1)
    ker = np.ones((k, k), np.uint8)
    bin_m = cv2.morphologyEx(bin_m, cv2.MORPH_CLOSE, ker)
    bin_m = cv2.morphologyEx(bin_m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    soft = np.clip((mask - 0.18) / (0.82 - 0.18), 0.0, 1.0)
    core = bin_m.astype(np.float32) / 255.0
    refined = 0.55 * soft + 0.45 * core

    if edge_feather > 0:
        sigma = float(edge_feather) * 0.65
        refined = cv2.GaussianBlur(refined, (0, 0), sigmaX=sigma, sigmaY=sigma)

    return np.clip(refined, 0.0, 1.0).astype(np.float32)


def apply_background_blur(
    rgb: np.ndarray,
    mask: np.ndarray,
    blur_intensity: int = 18,
    depth_warmth: int = 0,
) -> np.ndarray:
    """
    Keep the main subject crisp and blur ONLY the background using fast 0.5x
    matte-aware Gaussian bokeh so 2x/4K portraits process in under 1 second.
    """
    blur_intensity = int(np.clip(blur_intensity, 0, 50))
    if blur_intensity <= 0:
        return rgb.copy()

    h, w = rgb.shape[:2]
    m = mask.astype(np.float32)
    if m.shape[:2] != (h, w):
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
    m = np.clip(m, 0.0, 1.0)

    sw, sh = max(32, w // 2), max(32, h // 2)
    rgb_small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
    m_small = cv2.resize(m, (sw, sh), interpolation=cv2.INTER_AREA)
    bg_alpha_s = (1.0 - m_small)[:, :, None]

    sigma = max(1.0, (blur_intensity / 25.0) * (max(sw, sh) / 48.0))
    bg_num = cv2.GaussianBlur(rgb_small * bg_alpha_s, (0, 0), sigmaX=sigma, sigmaY=sigma)
    bg_den = np.maximum(cv2.GaussianBlur(bg_alpha_s, (0, 0), sigmaX=sigma, sigmaY=sigma), 1e-4)
    if bg_den.ndim == 2:
        bg_den = bg_den[:, :, None]
    bg_small = bg_num / bg_den

    if depth_warmth != 0:
        t = float(np.clip(depth_warmth, -30, 30)) / 100.0
        bg_small[:, :, 0] = np.clip(bg_small[:, :, 0] * (1.0 + t), 0, 255)
        bg_small[:, :, 2] = np.clip(bg_small[:, :, 2] * (1.0 - t), 0, 255)

    bg_blurred = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    fg_alpha = m[:, :, None]
    out = rgb.astype(np.float32) * fg_alpha + bg_blurred * (1.0 - fg_alpha)
    return np.clip(out, 0, 255).astype(np.uint8)


def _hex_to_rgb(hex_color: str):
    h = (hex_color or "#FFFFFF").strip().lstrip("#")
    if len(h) == 3:
        h = "".join(ch * 2 for ch in h)
    if len(h) != 6:
        return (255, 255, 255)
    try:
        return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
    except ValueError:
        return (255, 255, 255)


def make_preset_background(w: int, h: int, preset_name: str) -> np.ndarray:
    """Generate clean studio gradient/bokeh backgrounds without full coordinate grids."""
    # One-dimensional coordinates broadcast across the image. This avoids
    # allocating separate full-resolution X and Y coordinate arrays.
    yn = np.arange(h, dtype=np.float32) / max(1.0, float(h - 1))
    xn = np.arange(w, dtype=np.float32) / max(1.0, float(w - 1))
    y = yn[:, None]
    x = xn[None, :]
    dist = np.sqrt((x - 0.5) ** 2 + (y - 0.42) ** 2)

    if preset_name == "Studio Blue-Purple Glow":
        top = np.array([15, 28, 72], np.float32)
        bot = np.array([42, 20, 82], np.float32)
        bg = top * (1 - y[:, :, None]) + bot * y[:, :, None]
        glow = np.exp(-((x - 0.5) ** 2 + (y - 0.35) ** 2) / 0.14)[:, :, None]
        bg = bg + glow * np.array([45, 110, 210], np.float32)
    elif preset_name == "Soft Daylight Bokeh":
        c1 = np.array([196, 224, 248], np.float32)
        c2 = np.array([128, 174, 216], np.float32)
        bg = c1 * (1 - y[:, :, None]) + c2 * y[:, :, None]
        glow = np.exp(-dist ** 2 / 0.25)[:, :, None]
        bg = bg + glow * np.array([35, 35, 28], np.float32)
    elif preset_name == "Warm Sunset Studio":
        c1 = np.array([252, 184, 128], np.float32)
        c2 = np.array([92, 46, 86], np.float32)
        bg = c1 * (1 - y[:, :, None]) + c2 * y[:, :, None] + np.zeros((1, w, 1), dtype=np.float32)
    else:
        center = np.array([48, 62, 92], np.float32)
        edge = np.array([10, 14, 26], np.float32)
        t = np.clip(dist * 1.45, 0.0, 1.0)[:, :, None]
        bg = center * (1 - t) + edge * t

    return np.clip(bg, 0, 255).astype(np.uint8)


def _cover_resize(bg_rgb: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    bh, bw = bg_rgb.shape[:2]
    scale = max(target_w / max(1, bw), target_h / max(1, bh))
    nw, nh = max(1, int(round(bw * scale))), max(1, int(round(bh * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LANCZOS4
    resized = cv2.resize(bg_rgb, (nw, nh), interpolation=interp)
    y0 = max(0, (nh - target_h) // 2)
    x0 = max(0, (nw - target_w) // 2)
    # Return a crop view; the caller immediately converts it to float32.
    # Avoid an intermediate target-sized uint8 copy before that conversion.
    return resized[y0:y0 + target_h, x0:x0 + target_w]


def _transform_subject(
    rgb: np.ndarray,
    mask: np.ndarray,
    scale_pct: int = 100,
    offset_x: int = 0,
    offset_y: int = 0,
):
    h, w = rgb.shape[:2]
    m = np.asarray(mask, dtype=np.float32)
    if m.shape[:2] != (h, w):
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
    # Clip once into a fresh array; avoid astype(copy=True) followed by clip.
    # np.clip does not mutate the caller's mask.
    m = np.clip(m, 0.0, 1.0)

    if scale_pct == 100 and offset_x == 0 and offset_y == 0:
        # Keep the original uint8 source; compositing promotes it as needed.
        # Avoid an additional full-resolution float32 RGB allocation.
        return rgb, m

    sc = float(np.clip(scale_pct, 40, 160)) / 100.0
    sw = max(8, int(round(w * sc)))
    sh = max(8, int(round(h * sc)))
    interp = cv2.INTER_AREA if sc < 1.0 else cv2.INTER_LANCZOS4

    fg_s = cv2.resize(rgb, (sw, sh), interpolation=interp)
    m_s = cv2.resize(m, (sw, sh), interpolation=cv2.INTER_LINEAR)

    canvas_fg = np.zeros((h, w, 3), dtype=np.float32)
    canvas_m = np.zeros((h, w), dtype=np.float32)

    cx = (w - sw) // 2 + int(round(w * float(offset_x) / 100.0))
    cy = (h - sh) // 2 + int(round(h * float(offset_y) / 100.0))

    dx0, dy0 = max(0, cx), max(0, cy)
    dx1, dy1 = min(w, cx + sw), min(h, cy + sh)
    if dx1 > dx0 and dy1 > dy0:
        sx0, sy0 = dx0 - cx, dy0 - cy
        sx1, sy1 = sx0 + (dx1 - dx0), sy0 + (dy1 - dy0)
        canvas_fg[dy0:dy1, dx0:dx1] = fg_s[sy0:sy1, sx0:sx1]
        canvas_m[dy0:dy1, dx0:dx1] = m_s[sy0:sy1, sx0:sx1]

    return canvas_fg, np.clip(canvas_m, 0.0, 1.0)


def apply_background_replace(
    rgb: np.ndarray,
    mask: np.ndarray,
    bg_choice: str = "Transparent (PNG)",
    custom_color: str = "#FFFFFF",
    custom_bg_rgb: np.ndarray = None,
    scale_pct: int = 100,
    offset_x: int = 0,
    offset_y: int = 0,
) -> np.ndarray:
    """
    Replace or remove background cleanly.
    Returns RGBA (HxWx4) when bg_choice == 'Transparent (PNG)', otherwise RGB (HxWx3).
    """
    h, w = rgb.shape[:2]
    fg_f, m = _transform_subject(rgb, mask, scale_pct=scale_pct, offset_x=offset_x, offset_y=offset_y)
    alpha_u8 = np.clip(m * 255.0 + 0.5, 0, 255).astype(np.uint8)

    if bg_choice == "Transparent (PNG)":
        fg_u8 = np.clip(fg_f, 0, 255).astype(np.uint8)
        return np.dstack((fg_u8, alpha_u8))

    if bg_choice == "Custom Uploaded Image" and custom_bg_rgb is not None:
        bg = _cover_resize(custom_bg_rgb, w, h).astype(np.float32)
    elif bg_choice == "Custom Color":
        col = np.array(_hex_to_rgb(custom_color), dtype=np.float32)
        bg = np.broadcast_to(col, (h, w, 3)).copy()
    elif bg_choice in SOLID_BG_PRESETS:
        col = np.array(_hex_to_rgb(SOLID_BG_PRESETS[bg_choice]), dtype=np.float32)
        bg = np.broadcast_to(col, (h, w, 3)).copy()
    else:
        bg = make_preset_background(w, h, bg_choice).astype(np.float32)

    # Composite in-place to avoid several extra full-resolution RGB temporaries.
    # The background buffer is local to this call, so it is safe to reuse.
    a = m[:, :, None]
    out = np.multiply(fg_f, a, dtype=np.float32)
    np.multiply(bg, 1.0 - a, out=bg)
    np.add(out, bg, out=out)
    return np.clip(out, 0, 255).astype(np.uint8)