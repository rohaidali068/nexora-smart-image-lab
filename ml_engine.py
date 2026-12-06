"""
NEXORA Smart Image Lab - ml_engine.py
Real AI image restoration and super-resolution using Real-ESRGAN (ONNX Runtime)
and optional selective GFPGAN face restoration (ONNX Runtime).

Optimized for CPU laptops (Intel Core i5 / 8 GB RAM) and Streamlit Community Cloud,
with automatic GPU provider selection only when available, tiled inference, model caching,
progress callbacks, cancellation support, and explicit memory cleanup.
"""
import gc
import os
import threading
import time
import urllib.request

import cv2
import numpy as np

try:
    import onnxruntime as ort
except Exception:
    ort = None

try:
    import streamlit as st
except Exception:
    st = None

import config

HF = "https://huggingface.co/"

# Real-ESRGAN ONNX models (must match sidebar / Pro Studio selectors)
MODELS = {
    "Fast (recommended for laptops)": {
        "file": "realesr-general-x4v3.onnx",
        "urls": [
            HF + "relax123666/clearpic-models/resolve/main/realesr-general-x4v3.onnx",
        ],
        "min_mb": 1.0,
        "size_mb": 5,
        "max_side": 1280,
        "tile": 128,
        "pad": 12,
    },
    "Best quality (very slow)": {
        "file": "RealESRGAN_x4plus.onnx",
        "urls": [
            HF + "relax123666/clearpic-models/resolve/main/RealESRGAN_x4plus.onnx",
            HF + "baker76/upscale-models/resolve/main/RealESRGAN_x4plus.onnx",
        ],
        "min_mb": 50.0,
        "size_mb": 70,
        "max_side": 640,
        "tile": 96,
        "pad": 12,
    },
}
DEFAULT_MODEL = "Fast (recommended for laptops)"

# Optional selective GFPGAN ONNX face restoration model (~340 MB)
GFPGAN_MODEL = {
    "file": "GFPGANv1.4.onnx",
    "urls": [
        HF + "Neus/GFPGANv1.4/resolve/main/GFPGANv1.4.onnx",
        HF + "datasets/Gourieff/ReActor/resolve/main/models/facerestore_models/GFPGANv1.4.onnx",
    ],
    "min_mb": 200.0,
    "size_mb": 340,
}

SCALE = 4            # Native Real-ESRGAN 4x super-resolution factor
AI_BLEND = 0.78      # 78% AI reconstruction + 22% base texture for natural photos
FACE_BLEND = 0.42    # Conservative face blend to preserve identity, skin tone & expression
INSTALL_HINT = "ONNX Runtime is not installed. Run: python -m pip install onnxruntime"

_lock = threading.RLock()
_sessions = {}


def _info(model_name=None):
    return MODELS.get(model_name, MODELS[DEFAULT_MODEL])


def _model_path(model_name=None):
    return config.MODELS_DIR / _info(model_name)["file"]


def _gfpgan_path():
    return config.MODELS_DIR / GFPGAN_MODEL["file"]


def _available_providers():
    """Use GPU providers only when available; always fall back safely to CPU."""
    if ort is None:
        return []
    avail = ort.get_available_providers()
    ordered = []
    for provider in ("CUDAExecutionProvider", "DmlExecutionProvider", "CoreMLExecutionProvider"):
        if provider in avail:
            ordered.append(provider)
    if "CPUExecutionProvider" in avail:
        ordered.append("CPUExecutionProvider")
    return ordered or avail


# ----------------------------------------------------------------------
# Lightweight status checks (never trigger downloads or model loading)
# ----------------------------------------------------------------------
def ml_available():
    """Return True when ONNX Runtime is installed with a working provider."""
    try:
        return ort is not None and len(_available_providers()) > 0
    except Exception:
        return False


def model_ready(model_name=None):
    """Return True when the selected Real-ESRGAN ONNX file exists and is valid."""
    info = _info(model_name)
    path = _model_path(model_name)
    try:
        return path.exists() and path.stat().st_size >= info["min_mb"] * 1024 * 1024
    except OSError:
        return False


def gfpgan_ready():
    """Return True when optional GFPGANv1.4.onnx is present in models/."""
    path = _gfpgan_path()
    try:
        return path.exists() and path.stat().st_size >= GFPGAN_MODEL["min_mb"] * 1024 * 1024
    except OSError:
        return False


def ai_status(model_name=None):
    """Return diagnostic status dictionary for sidebar and Pro Studio UI."""
    available = ml_available()
    ready = model_ready(model_name)
    providers = _available_providers() if available else []
    accel = "GPU + CPU" if any(p != "CPUExecutionProvider" for p in providers) else "CPU"
    note = None
    error = None

    if not available:
        error = INSTALL_HINT
    elif not ready:
        note = (
            f"Model '{_info(model_name)['file']}' (~{_info(model_name)['size_mb']} MB) "
            "is not cached yet and will download once on first use."
        )

    return {
        "available": available,
        "ready": ready,
        "gfpgan_ready": gfpgan_ready(),
        "error": error,
        "note": note,
        "model": _info(model_name)["file"],
        "model_path": str(_model_path(model_name)),
        "providers": providers,
        "device": accel,
    }


# ----------------------------------------------------------------------
# One-time model download helper
# ----------------------------------------------------------------------
def _download_file(urls, dest, min_mb, progress=None, label="AI model"):
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".download")
    min_bytes = int(min_mb * 1024 * 1024)
    last_error = None

    for url in urls:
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
                raise RuntimeError("downloaded file is incomplete or too small")
            with open(tmp, "rb") as f:
                head = f.read(300).lower()
                if b"<html" in head or b"<!doctype" in head:
                    raise RuntimeError("received HTML page instead of binary ONNX model")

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
        f"Missing or unreachable {label} ({last_error}). "
        f"Download {urls[0]} manually and place it at: {dest}"
    )


def download_model(model_name=None, progress=None):
    """Download the Real-ESRGAN ONNX file once if it is missing."""
    info = _info(model_name)
    dest = _model_path(model_name)
    if model_ready(model_name):
        return dest
    return _download_file(info["urls"], dest, info["min_mb"], progress=progress, label=info["file"])


# ----------------------------------------------------------------------
# Cached ONNX Runtime session management
# ----------------------------------------------------------------------
def _build_ort_session(model_path_str: str):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, min(4, os.cpu_count() or 2))
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.enable_mem_pattern = True
    opts.enable_cpu_mem_arena = True
    return ort.InferenceSession(model_path_str, sess_options=opts, providers=_available_providers())


if st is not None:
    @st.cache_resource(show_spinner=False)
    def _cached_ort_session(model_path_str: str):
        return _build_ort_session(model_path_str)
else:
    def _cached_ort_session(model_path_str: str):
        with _lock:
            if model_path_str not in _sessions:
                _sessions[model_path_str] = _build_ort_session(model_path_str)
            return _sessions[model_path_str]


def _get_session(model_name=None):
    if not ml_available():
        raise RuntimeError(INSTALL_HINT)
    path = download_model(model_name)
    if not path.exists():
        raise FileNotFoundError(f"Real-ESRGAN model file not found at: {path}")
    return _cached_ort_session(str(path))


def _get_gfpgan_session():
    if not ml_available():
        raise RuntimeError(INSTALL_HINT)
    path = _gfpgan_path()
    if not gfpgan_ready():
        raise FileNotFoundError(
            f"Optional GFPGAN model not found at {path}. "
            f"Place {GFPGAN_MODEL['file']} (~{GFPGAN_MODEL['size_mb']} MB) in {config.MODELS_DIR} "
            "or run: python ml_engine.py --gfpgan"
        )
    return _cached_ort_session(str(path))


# ----------------------------------------------------------------------
# Tiled Real-ESRGAN inference
# ----------------------------------------------------------------------
def _run_tile(session, tile_bgr):
    rgb = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2RGB)
    x = np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
    inp_name = session.get_inputs()[0].name
    out_name = session.get_outputs()[0].name
    out = session.run([out_name], {inp_name: x})[0]
    out = np.nan_to_num(out[0].transpose(1, 2, 0), nan=0.0, posinf=1.0, neginf=0.0)
    out = (np.clip(out, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)


def _run_tiled(session, img, tile, pad, progress=None, cancel_check=None):
    h, w = img.shape[:2]
    f = SCALE
    out = np.zeros((h * f, w * f, 3), dtype=np.uint8)

    ys = list(range(0, h, tile))
    xs = list(range(0, w, tile))
    total_tiles = max(1, len(ys) * len(xs))
    done_tiles = 0

    for y in ys:
        for x in xs:
            if cancel_check is not None and cancel_check():
                raise InterruptedError("AI enhancement cancelled by user.")

            y0, x0 = max(0, y - pad), max(0, x - pad)
            y1, x1 = min(h, y + tile + pad), min(w, x + tile + pad)
            piece = np.ascontiguousarray(img[y0:y1, x0:x1])
            up = _run_tile(session, piece)
            cy, cx = (y - y0) * f, (x - x0) * f
            th, tw = min(tile, h - y) * f, min(tile, w - x) * f
            out[y * f:y * f + th, x * f:x * f + tw] = up[cy:cy + th, cx:cx + tw]

            done_tiles += 1
            if progress is not None:
                progress(done_tiles / total_tiles, done_tiles, total_tiles)

    return out


# ----------------------------------------------------------------------
# Optional selective GFPGAN portrait restoration (identity-preserving)
# ----------------------------------------------------------------------
def _restore_faces_gfpgan(bgr):
    """
    Apply GFPGANv1.4.onnx selectively only inside detected frontal face regions
    with feathered elliptical blending (FACE_BLEND) so identity, facial structure,
    eyes, nose, lips, natural skin tone, and hairstyle remain preserved.
    """
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(cascade_path)
    if cascade.empty():
        return bgr, 0

    H, W = bgr.shape[:2]
    r = 900.0 / max(H, W)
    small = cv2.resize(bgr, None, fx=r, fy=r, interpolation=cv2.INTER_AREA) if r < 1 else bgr
    r = min(r, 1.0)
    gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(max(40, int(small.shape[1] * 0.05)),) * 2,
    )
    if len(faces) == 0:
        return bgr, 0

    session = _get_gfpgan_session()
    inp_name = session.get_inputs()[0].name
    out_name = session.get_outputs()[0].name

    out_img = bgr.copy()
    restored_count = 0

    for (fx, fy, fw, fh) in faces:
        x, y, w, h = int(fx / r), int(fy / r), int(fw / r), int(fh / r)
        pad = int(0.35 * max(w, h))
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
        roi = out_img[y0:y1, x0:x1]
        if roi.size == 0 or roi.shape[0] < 32 or roi.shape[1] < 32:
            continue

        roi_512 = cv2.resize(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB), (512, 512), interpolation=cv2.INTER_CUBIC)
        tensor = (roi_512.astype(np.float32) / 255.0 - 0.5) / 0.5
        tensor = np.transpose(tensor, (2, 0, 1))[None, ...]

        pred = session.run([out_name], {inp_name: tensor})[0]
        pred = np.transpose(pred[0], (1, 2, 0))
        pred = np.clip((pred + 1.0) * 0.5, 0.0, 1.0)
        pred_bgr = cv2.cvtColor((pred * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2BGR)
        pred_roi = cv2.resize(pred_bgr, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_LANCZOS4)

        mask = np.zeros(roi.shape[:2], dtype=np.float32)
        cv2.ellipse(
            mask,
            (roi.shape[1] // 2, roi.shape[0] // 2),
            (max(1, int(roi.shape[1] * 0.42)), max(1, int(roi.shape[0] * 0.45))),
            0,
            0,
            360,
            FACE_BLEND,
            -1,
        )
        k = max(5, (int(0.18 * max(roi.shape[:2])) | 1))
        mask = cv2.GaussianBlur(mask, (k, k), 0)[:, :, None]

        blended = roi.astype(np.float32) * (1.0 - mask) + pred_roi.astype(np.float32) * mask
        out_img[y0:y1, x0:x1] = np.clip(blended, 0, 255).astype(np.uint8)
        restored_count += 1

    return out_img, restored_count


# ----------------------------------------------------------------------
# Public inference functions
# ----------------------------------------------------------------------
def ml_upscale_detailed(
    bgr,
    scale=4.0,
    model_name=None,
    face_restore=False,
    progress=None,
    cancel_check=None,
):
    """
    Perform genuine Real-ESRGAN ONNX restoration/upscaling on `bgr`.
    Supports scale=1.0 (original resolution restoration), 2.0, 4.0, or up to 4K.
    Returns (enhanced_bgr, metadata_dict).
    """
    if not isinstance(bgr, np.ndarray) or bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.size == 0:
        raise ValueError("Expected a valid BGR image.")

    t0 = time.time()
    scale = max(1.0, float(scale))
    info = _info(model_name)
    h, w = bgr.shape[:2]

    max_allowed_scale = config.MAX_OUTPUT_SIDE / float(max(h, w))
    eff_scale = min(scale, max(1.0, max_allowed_scale))
    target = (
        max(1, int(round(w * eff_scale))),
        max(1, int(round(h * eff_scale))),
    )

    session = _get_session(model_name)

    src = bgr
    if max(h, w) > info["max_side"]:
        r = info["max_side"] / float(max(h, w))
        src = cv2.resize(bgr, (max(1, int(w * r)), max(1, int(h * r))), interpolation=cv2.INTER_AREA)

    restored = _run_tiled(
        session,
        src,
        info["tile"],
        info["pad"],
        progress=progress,
        cancel_check=cancel_check,
    )

    interp = cv2.INTER_AREA if restored.shape[1] >= target[0] else cv2.INTER_LANCZOS4
    ai = cv2.resize(restored, target, interpolation=interp)
    base = bgr if target == (w, h) else cv2.resize(bgr, target, interpolation=cv2.INTER_LANCZOS4)
    out = np.ascontiguousarray(cv2.addWeighted(ai, AI_BLEND, base, 1.0 - AI_BLEND, 0))

    faces_restored = 0
    gfpgan_note = None
    if face_restore:
        if gfpgan_ready():
            out, faces_restored = _restore_faces_gfpgan(out)
        else:
            gfpgan_note = (
                f"Optional GFPGAN model ({GFPGAN_MODEL['file']}) is not installed in models/; "
                "Real-ESRGAN completed without GFPGAN."
            )

    del restored, ai, base
    gc.collect()

    meta = {
        "model_label": model_name or DEFAULT_MODEL,
        "model_file": info["file"],
        "orig_size": (w, h),
        "output_size": (out.shape[1], out.shape[0]),
        "elapsed": time.time() - t0,
        "faces_restored": faces_restored,
        "gfpgan_note": gfpgan_note,
    }
    return out, meta


def ml_upscale(bgr, scale=4.0, model_name=None):
    """Backward-compatible wrapper returning only the enhanced BGR image."""
    out, _ = ml_upscale_detailed(bgr, scale=scale, model_name=model_name)
    return out


if __name__ == "__main__":
    import sys

    print("ONNX Runtime installed:", ml_available())
    if not ml_available():
        print(INSTALL_HINT)
        sys.exit(1)

    print("Downloading default Real-ESRGAN model:", DEFAULT_MODEL)
    p = download_model(DEFAULT_MODEL, progress=lambda f: print(f"  {f * 100:5.1f}%", end="\r"))
    print("\nReady:", p)

    if "--all" in sys.argv:
        for name in MODELS:
            if name != DEFAULT_MODEL:
                print("Downloading:", name)
                p2 = download_model(name, progress=lambda f: print(f"  {f * 100:5.1f}%", end="\r"))
                print("\nReady:", p2)

    if "--gfpgan" in sys.argv:
        print("Downloading optional GFPGANv1.4.onnx (~340 MB)...")
        gp = _download_file(
            GFPGAN_MODEL["urls"],
            _gfpgan_path(),
            GFPGAN_MODEL["min_mb"],
            progress=lambda f: print(f"  {f * 100:5.1f}%", end="\r"),
            label=GFPGAN_MODEL["file"],
        )
        print("\nGFPGAN ready:", gp)