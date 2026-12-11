"""
NEXORA Smart Image Lab - ml_engine.py
Genuine CPU/GPU ONNX Runtime AI engines (speed- & Remini-quality optimized):
  1. Super-Resolution: Real-ESRGAN (realesr-general-x4v3.onnx ~5 MB, RealESRGAN_x4plus.onnx ~70 MB)
  2. AI Deblurring:    NAFNet REDS-64 (deblurring_nafnet_2025may.onnx ~91.7 MB, OpenCV Zoo)
  3. Face Restoration: Optional GFPGAN (GFPGANv1.4.onnx ~340 MB) with adjustable strength

Memory-safe for Intel Core i5-7300U (8 GB RAM) & Streamlit Community Cloud:
- Caches lightweight models and keeps at most 1 heavy (>30 MB) ONNX session in RAM.
"""
from collections import OrderedDict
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

import config

HF = "https://huggingface.co/"

# 1. Super-Resolution Models (Real-ESRGAN ONNX)
MODELS = {
    "Fast (recommended for laptops)": {
        "file": "realesr-general-x4v3.onnx",
        "urls": [
            HF + "relax123666/clearpic-models/resolve/main/realesr-general-x4v3.onnx",
        ],
        "min_mb": 1.0,
        "size_mb": 5,
        "max_side": 1024,
        "tile": 256,
        "pad": 16,
        "heavy": False,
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
        "tile": 192,
        "pad": 16,
        "heavy": True,
    },
}
DEFAULT_MODEL = "Fast (recommended for laptops)"

# 2. Genuine AI Deblurring Model (NAFNet INT8 ONNX from OpenCV Model Zoo)
DEBLUR_MODEL = {
    "file": "deblurring_nafnet_2025may.onnx",
    "urls": [
        HF + "opencv/deblurring_nafnet/resolve/main/deblurring_nafnet_2025may.onnx",
    ],
    "min_mb": 60.0,
    "size_mb": 92,
    "max_side": 640,
    "tile": 256,
    "pad": 16,
    "heavy": True,
}

# 3. Optional Selective Face Restoration Model (GFPGAN v1.4 ONNX)
GFPGAN_MODEL = {
    "file": "GFPGANv1.4.onnx",
    "urls": [
        HF + "Neus/GFPGANv1.4/resolve/main/GFPGANv1.4.onnx",
        HF + "datasets/Gourieff/ReActor/resolve/main/models/facerestore_models/GFPGANv1.4.onnx",
    ],
    "min_mb": 200.0,
    "size_mb": 340,
    "heavy": True,
}

SCALE = 4
AI_BLEND = 0.92      # Crisp AI reconstruction anchored with 8% natural detail
FACE_BLEND = 0.65    # Default identity-preserving GFPGAN blend when enabled
INSTALL_HINT = "ONNX Runtime is not installed. Run: python -m pip install onnxruntime"

_lock = threading.RLock()
_light_sessions = {}
_heavy_sessions = OrderedDict()


def _info(model_name=None):
    return MODELS.get(model_name, MODELS[DEFAULT_MODEL])


def _model_path(model_name=None):
    return config.MODELS_DIR / _info(model_name)["file"]


def _deblur_path():
    return config.MODELS_DIR / DEBLUR_MODEL["file"]


def _gfpgan_path():
    return config.MODELS_DIR / GFPGAN_MODEL["file"]


def _available_providers():
    if ort is None:
        return []
    avail = ort.get_available_providers()
    ordered = []
    for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CoreMLExecutionProvider"):
        if p in avail:
            ordered.append(p)
    if "CPUExecutionProvider" in avail:
        ordered.append("CPUExecutionProvider")
    return ordered or avail


# ----------------------------------------------------------------------
# Honest Status Checks
# ----------------------------------------------------------------------
def ml_available() -> bool:
    try:
        return ort is not None and len(_available_providers()) > 0
    except Exception:
        return False


def model_ready(model_name=None) -> bool:
    info = _info(model_name)
    path = _model_path(model_name)
    try:
        return path.exists() and path.stat().st_size >= info["min_mb"] * 1024 * 1024
    except OSError:
        return False


def deblur_ready() -> bool:
    path = _deblur_path()
    try:
        return path.exists() and path.stat().st_size >= DEBLUR_MODEL["min_mb"] * 1024 * 1024
    except OSError:
        return False


def gfpgan_ready() -> bool:
    path = _gfpgan_path()
    try:
        return path.exists() and path.stat().st_size >= GFPGAN_MODEL["min_mb"] * 1024 * 1024
    except OSError:
        return False


def is_model_loaded(model_name=None) -> bool:
    key = str(_model_path(model_name))
    with _lock:
        return key in _light_sessions or key in _heavy_sessions


def ai_status(model_name=None) -> dict:
    available = ml_available()
    ready = model_ready(model_name)
    loaded = is_model_loaded(model_name)
    providers = _available_providers() if available else []
    accel = "GPU + CPU" if any(p != "CPUExecutionProvider" for p in providers) else "CPU"
    note = None
    error = None

    if not available:
        error = INSTALL_HINT
        model_state = "AI Model: Not Available"
        restoration_state = "AI Restoration: Unavailable"
    elif loaded:
        model_state = "AI Model: Loaded"
        restoration_state = "AI Restoration: Ready"
    elif ready:
        model_state = "AI Model: Cached on Disk (Ready)"
        restoration_state = "AI Restoration: Ready"
    else:
        model_state = "AI Model: Not Downloaded Yet"
        restoration_state = "AI Restoration: Ready (downloads on first use)"
        note = (
            f"Model '{_info(model_name)['file']}' (~{_info(model_name)['size_mb']} MB) "
            "is not in models/ yet and will download once on first AI run."
        )

    return {
        "available": available,
        "ready": ready,
        "loaded": loaded,
        "model_state": model_state,
        "restoration_state": restoration_state,
        "deblur_ready": deblur_ready(),
        "gfpgan_ready": gfpgan_ready(),
        "error": error,
        "note": note,
        "model": _info(model_name)["file"],
        "model_path": str(_model_path(model_name)),
        "providers": providers,
        "device": accel,
    }


def preload_check(model_name=None) -> tuple:
    """Safely verify that the ONNX model file loads into InferenceSession."""
    try:
        _get_session(model_name)
        return True, "AI Model: Loaded"
    except Exception as exc:
        return False, f"AI Model: Not Available ({exc})"


# ----------------------------------------------------------------------
# Model Downloader (one-time)
# ----------------------------------------------------------------------
def _download_file(urls, dest, min_mb, progress=None, label="AI model"):
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".download")
    min_bytes = int(min_mb * 1024 * 1024)
    last_error = None

    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "NEXORA-Smart-Image-Lab"})
            with urllib.request.urlopen(req, timeout=120) as resp:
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
    info = _info(model_name)
    dest = _model_path(model_name)
    if model_ready(model_name):
        return dest
    return _download_file(info["urls"], dest, info["min_mb"], progress=progress, label=info["file"])


def download_deblur_model(progress=None):
    dest = _deblur_path()
    if deblur_ready():
        return dest
    return _download_file(
        DEBLUR_MODEL["urls"], dest, DEBLUR_MODEL["min_mb"], progress=progress, label=DEBLUR_MODEL["file"]
    )


def download_gfpgan_model(progress=None):
    dest = _gfpgan_path()
    if gfpgan_ready():
        return dest
    return _download_file(
        GFPGAN_MODEL["urls"], dest, GFPGAN_MODEL["min_mb"], progress=progress, label=GFPGAN_MODEL["file"]
    )


# ----------------------------------------------------------------------
# Memory-Safe Session Cache (max 1 heavy >30 MB model in RAM at once)
# ----------------------------------------------------------------------
def _build_ort_session(model_path_str: str):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, min(4, os.cpu_count() or 2))
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.enable_mem_pattern = True
    opts.enable_cpu_mem_arena = True
    return ort.InferenceSession(model_path_str, sess_options=opts, providers=_available_providers())


def _get_cached_session(model_path_str: str, heavy: bool):
    with _lock:
        if not heavy:
            if model_path_str not in _light_sessions:
                _light_sessions[model_path_str] = _build_ort_session(model_path_str)
            return _light_sessions[model_path_str]

        if model_path_str in _heavy_sessions:
            _heavy_sessions.move_to_end(model_path_str)
            return _heavy_sessions[model_path_str]

        while len(_heavy_sessions) >= 1:
            _, old_sess = _heavy_sessions.popitem(last=False)
            del old_sess
            gc.collect()

        sess = _build_ort_session(model_path_str)
        _heavy_sessions[model_path_str] = sess
        return sess


def _get_session(model_name=None):
    if not ml_available():
        raise RuntimeError(INSTALL_HINT)
    info = _info(model_name)
    path = download_model(model_name)
    if not path.exists():
        raise FileNotFoundError(f"Real-ESRGAN model not found at: {path}")
    return _get_cached_session(str(path), heavy=bool(info.get("heavy", False)))


def _get_deblur_session():
    if not ml_available():
        raise RuntimeError(INSTALL_HINT)
    path = _deblur_path()
    if not deblur_ready():
        raise FileNotFoundError(
            f"NAFNet deblurring model ({DEBLUR_MODEL['file']}) is missing from {config.MODELS_DIR}. "
            "Download it via the sidebar button or `python ml_engine.py --deblur`."
        )
    return _get_cached_session(str(path), heavy=True)


def _get_gfpgan_session():
    if not ml_available():
        raise RuntimeError(INSTALL_HINT)
    path = _gfpgan_path()
    if not gfpgan_ready():
        raise FileNotFoundError(
            f"Optional GFPGAN model ({GFPGAN_MODEL['file']}) is missing from {config.MODELS_DIR}. "
            "Download it via the sidebar button or `python ml_engine.py --gfpgan`."
        )
    return _get_cached_session(str(path), heavy=True)


# ----------------------------------------------------------------------
# Tiled NAFNet AI Deblurring
# ----------------------------------------------------------------------
def ai_deblur(bgr, strength=0.88, progress=None, cancel_check=None):
    if not isinstance(bgr, np.ndarray) or bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.size == 0:
        raise ValueError("Expected a valid BGR image.")

    session = _get_deblur_session()
    inp_meta = session.get_inputs()[0]
    inp_name = inp_meta.name
    out_name = session.get_outputs()[0].name
    inp_shape = inp_meta.shape
    fixed_hw = (
        isinstance(inp_shape[2], int) and isinstance(inp_shape[3], int)
        and inp_shape[2] > 0 and inp_shape[3] > 0
    )

    h, w = bgr.shape[:2]
    max_s = DEBLUR_MODEL["max_side"]
    src = bgr
    if max(h, w) > max_s:
        r = max_s / float(max(h, w))
        src = cv2.resize(bgr, (max(1, int(w * r)), max(1, int(h * r))), interpolation=cv2.INTER_AREA)

    sh, sw = src.shape[:2]

    if fixed_hw:
        fh, fw = int(inp_shape[2]), int(inp_shape[3])
        if progress is not None:
            progress(0.25, 1, 2)
        resized = cv2.resize(src, (fw, fh), interpolation=cv2.INTER_AREA if max(sh, sw) > max(fh, fw) else cv2.INTER_CUBIC)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = np.transpose(rgb, (2, 0, 1))[None, ...]
        pred = session.run([out_name], {inp_name: tensor})[0]
        pred = np.nan_to_num(pred[0].transpose(1, 2, 0), nan=0.0, posinf=1.0, neginf=0.0)
        pred_u8 = (np.clip(pred, 0.0, 1.0) * 255.0).round().astype(np.uint8)
        out = cv2.resize(cv2.cvtColor(pred_u8, cv2.COLOR_RGB2BGR), (sw, sh), interpolation=cv2.INTER_LANCZOS4)
        if progress is not None:
            progress(1.0, 2, 2)
    else:
        tile = DEBLUR_MODEL["tile"]
        pad = DEBLUR_MODEL["pad"]
        out = np.zeros_like(src, dtype=np.uint8)
        ys = list(range(0, sh, tile))
        xs = list(range(0, sw, tile))
        total = max(1, len(ys) * len(xs))
        done = 0

        for y in ys:
            for x in xs:
                if cancel_check is not None and cancel_check():
                    raise InterruptedError("AI deblurring cancelled by user.")

                y0, x0 = max(0, y - pad), max(0, x - pad)
                y1, x1 = min(sh, y + tile + pad), min(sw, x + tile + pad)
                piece = src[y0:y1, x0:x1]
                ph, pw = piece.shape[:2]

                pad_h = (32 - (ph % 32)) % 32
                pad_w = (32 - (pw % 32)) % 32
                if pad_h or pad_w:
                    piece_p = cv2.copyMakeBorder(piece, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
                else:
                    piece_p = piece

                rgb = cv2.cvtColor(piece_p, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                tensor = np.transpose(rgb, (2, 0, 1))[None, ...]
                pred = session.run([out_name], {inp_name: tensor})[0]
                pred = np.nan_to_num(pred[0].transpose(1, 2, 0), nan=0.0, posinf=1.0, neginf=0.0)
                pred_u8 = (np.clip(pred[:ph, :pw], 0.0, 1.0) * 255.0).round().astype(np.uint8)
                pred_bgr = cv2.cvtColor(pred_u8, cv2.COLOR_RGB2BGR)

                cy, cx = y - y0, x - x0
                th, tw = min(tile, sh - y), min(tile, sw - x)
                out[y:y + th, x:x + tw] = pred_bgr[cy:cy + th, cx:cx + tw]

                done += 1
                if progress is not None:
                    progress(done / total, done, total)

    if out.shape[:2] != (h, w):
        out = cv2.resize(out, (w, h), interpolation=cv2.INTER_LANCZOS4)

    alpha = float(np.clip(strength, 0.0, 1.0))
    if alpha < 0.99:
        out = cv2.addWeighted(out, alpha, bgr, 1.0 - alpha, 0)
    del session
    gc.collect()
    return np.ascontiguousarray(out)


# ----------------------------------------------------------------------
# Tiled Real-ESRGAN Super-Resolution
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
# Optional Selective GFPGAN Portrait Restoration (Identity-Preserving)
# ----------------------------------------------------------------------
def _detect_faces_for_gfpgan(bgr):
    H, W = bgr.shape[:2]
    r = 900.0 / max(H, W)
    small = cv2.resize(bgr, None, fx=r, fy=r, interpolation=cv2.INTER_AREA) if r < 1 else bgr
    r = min(r, 1.0)
    gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
    min_sz = (max(36, int(small.shape[1] * 0.055)),) * 2

    cascades = (
        "haarcascade_frontalface_default.xml",
        "haarcascade_frontalface_alt2.xml",
        "haarcascade_frontalface_alt.xml",
    )
    for neighbors in (4, 2):
        for cname in cascades:
            cpath = cv2.data.haarcascades + cname
            cascade = cv2.CascadeClassifier(cpath)
            if cascade.empty():
                continue
            found = cascade.detectMultiScale(
                gray,
                scaleFactor=1.08 if neighbors == 2 else 1.1,
                minNeighbors=neighbors,
                minSize=min_sz,
            )
            if len(found) > 0:
                return [
                    (int(fx / r), int(fy / r), int(fw / r), int(fh / r))
                    for (fx, fy, fw, fh) in found
                ]
    return []


def _restore_faces_gfpgan(bgr, blend_strength=FACE_BLEND):
    faces = _detect_faces_for_gfpgan(bgr)
    if not faces:
        return bgr, 0

    H, W = bgr.shape[:2]
    session = _get_gfpgan_session()
    inp_name = session.get_inputs()[0].name
    out_name = session.get_outputs()[0].name

    blend_cap = float(np.clip(blend_strength, 0.15, 0.82))
    out_img = bgr.copy()
    restored_count = 0

    for (x, y, w, h) in faces:
        pad = int(0.38 * max(w, h))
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
            (max(1, int(roi.shape[1] * 0.42)), max(1, int(roi.shape[0] * 0.46))),
            0,
            0,
            360,
            blend_cap,
            -1,
        )
        k = max(5, (int(0.20 * max(roi.shape[:2])) | 1))
        mask = cv2.GaussianBlur(mask, (k, k), 0)[:, :, None]

        blended = roi.astype(np.float32) * (1.0 - mask) + pred_roi.astype(np.float32) * mask
        out_img[y0:y1, x0:x1] = np.clip(blended, 0, 255).astype(np.uint8)
        restored_count += 1

    del session
    gc.collect()
    return out_img, restored_count


# ----------------------------------------------------------------------
# Unified Public AI Restoration Pipeline
# ----------------------------------------------------------------------
def ml_upscale_detailed(
    bgr,
    scale=4.0,
    model_name=None,
    face_restore=False,
    face_strength=FACE_BLEND,
    deblur=False,
    progress=None,
    cancel_check=None,
):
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

    work = bgr
    deblur_used = False
    deblur_note = None
    if deblur:
        if deblur_ready():
            work = ai_deblur(work, strength=0.88, progress=progress, cancel_check=cancel_check)
            deblur_used = True
        else:
            deblur_note = (
                f"Optional NAFNet deblur model ({DEBLUR_MODEL['file']}) is not installed in models/; "
                "proceeding with Real-ESRGAN super-resolution."
            )

    session = _get_session(model_name)

    src = work
    if max(h, w) > info["max_side"]:
        r = info["max_side"] / float(max(h, w))
        src = cv2.resize(work, (max(1, int(w * r)), max(1, int(h * r))), interpolation=cv2.INTER_AREA)

    restored = _run_tiled(
        session,
        src,
        info["tile"],
        info["pad"],
        progress=progress,
        cancel_check=cancel_check,
    )

    del session
    gc.collect()

    interp = cv2.INTER_AREA if restored.shape[1] >= target[0] else cv2.INTER_LANCZOS4
    ai = cv2.resize(restored, target, interpolation=interp)
    base = work if target == (w, h) else cv2.resize(work, target, interpolation=cv2.INTER_LANCZOS4)
    out = np.ascontiguousarray(cv2.addWeighted(ai, AI_BLEND, base, 1.0 - AI_BLEND, 0))

    faces_restored = 0
    gfpgan_note = None
    if face_restore:
        if gfpgan_ready():
            out, faces_restored = _restore_faces_gfpgan(out, blend_strength=face_strength)
        else:
            gfpgan_note = (
                f"Optional GFPGAN model ({GFPGAN_MODEL['file']}) is not installed in models/; "
                "Real-ESRGAN completed without GFPGAN."
            )

    del restored, ai, base, work
    gc.collect()

    meta = {
        "model_label": model_name or DEFAULT_MODEL,
        "model_file": info["file"],
        "deblur_used": deblur_used,
        "deblur_note": deblur_note,
        "orig_size": (w, h),
        "output_size": (out.shape[1], out.shape[0]),
        "elapsed": time.time() - t0,
        "faces_restored": faces_restored,
        "gfpgan_note": gfpgan_note,
    }
    return out, meta


def ml_upscale(bgr, scale=4.0, model_name=None):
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

    if "--deblur" in sys.argv or "--all" in sys.argv:
        print("Downloading NAFNet deblurring model (~92 MB)...")
        pd_path = download_deblur_model(progress=lambda f: print(f"  {f * 100:5.1f}%", end="\r"))
        print("\nNAFNet ready:", pd_path)

    if "--all" in sys.argv:
        for name in MODELS:
            if name != DEFAULT_MODEL:
                print("Downloading:", name)
                p2 = download_model(name, progress=lambda f: print(f"  {f * 100:5.1f}%", end="\r"))
                print("\nReady:", p2)

    if "--gfpgan" in sys.argv:
        print("Downloading optional GFPGANv1.4.onnx (~340 MB)...")
        gp = download_gfpgan_model(progress=lambda f: print(f"  {f * 100:5.1f}%", end="\r"))
        print("\nGFPGAN ready:", gp)