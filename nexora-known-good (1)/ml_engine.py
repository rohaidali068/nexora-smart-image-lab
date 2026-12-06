"""
NEXORA Smart Image Lab - ml_engine.py
AI upscaling with Real-ESRGAN (ONNX Runtime, runs on the CPU).

What you need:
    python -m pip install onnxruntime
The AI model file is downloaded automatically the first time you use it
(one time only) and is saved in the "models" folder.

You can also download it before running the app:
    python ml_engine.py

Used by app.py:
    ml_available()                      -> True if ONNX Runtime is installed
    ai_status(model_name)               -> info for the sidebar
    ml_upscale(bgr, scale, model_name)  -> AI-upscaled BGR image
"""
import os
import threading
import urllib.request

import cv2
import numpy as np

try:
    import onnxruntime as ort
except Exception:          # not installed
    ort = None

import config

HF = "https://huggingface.co/"

# name shown in the sidebar -> model details
MODELS = {
    "Fast (recommended for laptops)": {
        "file": "realesr-general-x4v3.onnx",
        "urls": [HF + "relax123666/clearpic-models/resolve/main/realesr-general-x4v3.onnx"],
        "min_mb": 1.0, "size_mb": 5,
        "max_side": 1280, "tile": 128, "pad": 12,
    },
    "Best quality (very slow)": {
        "file": "RealESRGAN_x4plus.onnx",
        "urls": [
            HF + "relax123666/clearpic-models/resolve/main/RealESRGAN_x4plus.onnx",
            HF + "baker76/upscale-models/resolve/main/RealESRGAN_x4plus.onnx",
        ],
        "min_mb": 50.0, "size_mb": 70,
        "max_side": 512, "tile": 96, "pad": 12,
    },
}
DEFAULT_MODEL = "Fast (recommended for laptops)"

SCALE = 4            # these models always enlarge 4x
AI_BLEND = 0.7       # 70% AI detail + 30% original texture (keeps real faces natural)
INSTALL_HINT = "ONNX Runtime is not installed. In the terminal run: python -m pip install onnxruntime"

_lock = threading.RLock()
_sessions = {}


def _info(model_name=None):
    return MODELS.get(model_name, MODELS[DEFAULT_MODEL])


def _model_path(model_name=None):
    return config.MODELS_DIR / _info(model_name)["file"]


# ----------------------------------------------------------------------
# Status (cheap: never loads or downloads anything)
# ----------------------------------------------------------------------
def ml_available():
    """True when ONNX Runtime is installed. The model itself is fetched on first use."""
    try:
        return ort is not None and "CPUExecutionProvider" in ort.get_available_providers()
    except Exception:
        return False


def model_ready(model_name=None):
    """True when the model file is already downloaded."""
    info = _info(model_name)
    path = _model_path(model_name)
    try:
        return path.exists() and path.stat().st_size >= info["min_mb"] * 1024 * 1024
    except OSError:
        return False


def ai_status(model_name=None):
    """Information for the sidebar."""
    available = ml_available()
    ready = model_ready(model_name)
    note = None
    error = None
    if not available:
        error = INSTALL_HINT
    elif not ready:
        note = (f"The AI model (about {_info(model_name)['size_mb']} MB) downloads "
                "automatically the first time you enhance with AI.")
    return {
        "available": available, "ready": ready, "error": error, "note": note,
        "model": _info(model_name)["file"], "model_path": str(_model_path(model_name)),
        "providers": ort.get_available_providers() if ort is not None else [],
    }


# ----------------------------------------------------------------------
# Model download (one time)
# ----------------------------------------------------------------------
def download_model(model_name=None, progress=None):
    """Download the model file if it is missing. progress(fraction 0..1) is optional."""
    info = _info(model_name)
    dest = _model_path(model_name)
    if model_ready(model_name):
        return dest
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".download")
    min_bytes = int(info["min_mb"] * 1024 * 1024)

    last_error = None
    for url in info["urls"]:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "NEXORA-Smart-Image-Lab"})
            with urllib.request.urlopen(req, timeout=60) as resp:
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
                raise RuntimeError("the downloaded file is too small (not a model)")
            with open(tmp, "rb") as f:
                if f.read(300).lower().find(b"<html") >= 0:
                    raise RuntimeError("the download was a web page, not a model")
            os.replace(tmp, dest)
            if progress:
                progress(1.0)
            return dest
        except Exception as e:
            last_error = e
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass
    raise RuntimeError(
        f"Could not download the AI model ({last_error}). Check your internet, or download "
        f"{info['urls'][0]} yourself and save it as {dest}"
    )


def _get_session(model_name=None):
    if not ml_available():
        raise RuntimeError(INSTALL_HINT)
    path = download_model(model_name)
    key = str(path)
    with _lock:
        if key not in _sessions:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = max(1, min(4, os.cpu_count() or 2))
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            _sessions[key] = ort.InferenceSession(
                key, sess_options=opts, providers=["CPUExecutionProvider"])
        return _sessions[key]


# ----------------------------------------------------------------------
# Running the model in small tiles (keeps memory low on laptops)
# ----------------------------------------------------------------------
def _run_tile(session, tile_bgr):
    rgb = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2RGB)
    x = np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
    out = session.run([session.get_outputs()[0].name], {session.get_inputs()[0].name: x})[0]
    out = np.nan_to_num(out[0].transpose(1, 2, 0), nan=0.0, posinf=1.0, neginf=0.0)
    out = (np.clip(out, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)


def _run_tiled(session, img, tile, pad):
    h, w = img.shape[:2]
    f = SCALE
    out = np.zeros((h * f, w * f, 3), dtype=np.uint8)
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            y0, x0 = max(0, y - pad), max(0, x - pad)
            y1, x1 = min(h, y + tile + pad), min(w, x + tile + pad)
            piece = np.ascontiguousarray(img[y0:y1, x0:x1])
            up = _run_tile(session, piece)
            cy, cx = (y - y0) * f, (x - x0) * f
            th, tw = min(tile, h - y) * f, min(tile, w - x) * f
            out[y * f:y * f + th, x * f:x * f + tw] = up[cy:cy + th, cx:cx + tw]
    return out


def ml_upscale(bgr, scale=4.0, model_name=None):
    """
    AI-upscale a BGR image by `scale` (any value above 1).
    The AI result is mixed with the original texture so real faces stay natural.
    """
    if not isinstance(bgr, np.ndarray) or bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.size == 0:
        raise ValueError("Expected a valid BGR image.")
    scale = float(scale)
    if scale <= 1.001:
        return bgr.copy()

    info = _info(model_name)
    h, w = bgr.shape[:2]
    target = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))

    session = _get_session(model_name)          # downloads the model on first use

    # big photos are reduced first so the AI step stays fast enough
    src = bgr
    if max(h, w) > info["max_side"]:
        r = info["max_side"] / float(max(h, w))
        src = cv2.resize(bgr, (max(1, int(w * r)), max(1, int(h * r))), interpolation=cv2.INTER_AREA)

    restored = _run_tiled(session, src, info["tile"], info["pad"])

    interp = cv2.INTER_AREA if restored.shape[1] >= target[0] else cv2.INTER_LANCZOS4
    ai = cv2.resize(restored, target, interpolation=interp)
    base = cv2.resize(bgr, target, interpolation=cv2.INTER_LANCZOS4)
    return np.ascontiguousarray(cv2.addWeighted(ai, AI_BLEND, base, 1.0 - AI_BLEND, 0))


if __name__ == "__main__":
    # Run:  python ml_engine.py   -> downloads the model before you start the app
    print("ONNX Runtime installed:", ml_available())
    if not ml_available():
        print(INSTALL_HINT)
    else:
        for name in MODELS:
            if name == DEFAULT_MODEL:
                print("Downloading:", name)
                path = download_model(name, progress=lambda p: print(f"  {p * 100:5.1f}%", end="\r"))
                print("\nReady:", path)
