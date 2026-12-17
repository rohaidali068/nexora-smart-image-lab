"""
NEXORA Smart Image Lab - ml_engine.py
True Two-Stage ONNX Runtime AI Restoration Pipeline (CPU & 8 GB RAM optimized):
  Stage 1 (General Restoration): Optional NAFNet AI Deblurring -> Real-ESRGAN Super-Resolution
  Stage 2 (Face Restoration):    YuNet 5-Point Landmark Alignment -> GFPGAN v1.4 or CodeFormer -> Inverse Warp Blend

Models (cached in models/, max 1 heavy >30 MB session in RAM at once):
  - face_detection_yunet_2023mar.onnx (~0.23 MB, auto-downloads when face restore runs)
  - realesr-general-x4v3.onnx (~5 MB) / RealESRGAN_x4plus.onnx (~67 MB)
  - deblurring_nafnet_2025may.onnx (~92 MB, optional)
  - GFPGANv1.4.onnx (~340 MB, optional)
  - codeformer.onnx (~377 MB, optional with adjustable fidelity)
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

# 1. Stage 1 Super-Resolution Models (Real-ESRGAN ONNX)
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

# 2. Optional AI Deblurring Model (NAFNet ONNX)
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

# 3. Tiny 5-Point Face Landmark Detector (YuNet ONNX, ~233 KB)
YUNET_MODEL = {
    "file": "face_detection_yunet_2023mar.onnx",
    "urls": [
        HF + "opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
        HF + "pollen-robotics/face_detection_yunet_2023mar/resolve/main/face_detection_yunet_2023mar.onnx",
    ],
    "min_mb": 0.15,
    "size_mb": 0.23,
}

# 4. Stage 2 Optional Face Restoration Models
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

CODEFORMER_MODEL = {
    "file": "codeformer.onnx",
    "urls": [
        HF + "facefusion/models-3.0.0/resolve/main/codeformer.onnx",
        "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/codeformer.onnx",
    ],
    "min_mb": 250.0,
    "size_mb": 377,
    "heavy": True,
}

FACE_MODELS = ["GFPGAN v1.4", "CodeFormer (Identity Fidelity)"]

# Standard 5-point FFHQ 512x512 alignment template (rEye, lEye, nose, rMouth, lMouth)
_FFHQ_512 = np.array(
    [
        [192.98138, 239.94708],
        [318.90277, 240.19360],
        [256.63416, 314.01935],
        [201.26117, 371.41043],
        [313.08905, 371.15118],
    ],
    dtype=np.float32,
)

SCALE = 4
# Default and bounded adaptive blend weights. These are heuristics, not an
# identity-preservation guarantee; real-photo evaluation is still required.
AI_BLEND = 0.90
AI_BLEND_MIN = 0.86
AI_BLEND_MAX = 0.92
FACE_BLEND = 0.72
INSTALL_HINT = "ONNX Runtime is not installed. Run: python -m pip install onnxruntime"

_lock = threading.RLock()
_light_sessions = {}
_heavy_sessions = OrderedDict()

# Reuse small detector objects instead of rebuilding them for every image.
_yunet_detector = None
_yunet_detector_lock = threading.RLock()
_haar_cascades = {}
_haar_cascade_lock = threading.RLock()


def _info(model_name=None):
    return MODELS.get(model_name, MODELS[DEFAULT_MODEL])


def _model_path(model_name=None):
    return config.MODELS_DIR / _info(model_name)["file"]


def _deblur_path():
    return config.MODELS_DIR / DEBLUR_MODEL["file"]


def _yunet_path():
    return config.MODELS_DIR / YUNET_MODEL["file"]


def _gfpgan_path():
    return config.MODELS_DIR / GFPGAN_MODEL["file"]


def _codeformer_path():
    return config.MODELS_DIR / CODEFORMER_MODEL["file"]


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


def codeformer_ready() -> bool:
    path = _codeformer_path()
    try:
        return path.exists() and path.stat().st_size >= CODEFORMER_MODEL["min_mb"] * 1024 * 1024
    except OSError:
        return False


def face_model_ready(face_model: str = "GFPGAN v1.4") -> bool:
    if "CodeFormer" in (face_model or ""):
        return codeformer_ready()
    return gfpgan_ready()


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
        "codeformer_ready": codeformer_ready(),
        "error": error,
        "note": note,
        "model": _info(model_name)["file"],
        "model_path": str(_model_path(model_name)),
        "providers": providers,
        "device": accel,
    }


def preload_check(model_name=None) -> tuple:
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
            with urllib.request.urlopen(req, timeout=180) as resp:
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


def download_yunet_model(progress=None):
    dest = _yunet_path()
    if dest.exists() and dest.stat().st_size >= YUNET_MODEL["min_mb"] * 1024 * 1024:
        return dest
    return _download_file(
        YUNET_MODEL["urls"], dest, YUNET_MODEL["min_mb"], progress=progress, label=YUNET_MODEL["file"]
    )


def download_gfpgan_model(progress=None):
    dest = _gfpgan_path()
    if gfpgan_ready():
        return dest
    return _download_file(
        GFPGAN_MODEL["urls"], dest, GFPGAN_MODEL["min_mb"], progress=progress, label=GFPGAN_MODEL["file"]
    )


def download_codeformer_model(progress=None):
    dest = _codeformer_path()
    if codeformer_ready():
        return dest
    return _download_file(
        CODEFORMER_MODEL["urls"], dest, CODEFORMER_MODEL["min_mb"], progress=progress, label=CODEFORMER_MODEL["file"]
    )


def download_face_model(face_model: str = "GFPGAN v1.4", progress=None):
    if "CodeFormer" in (face_model or ""):
        return download_codeformer_model(progress=progress)
    return download_gfpgan_model(progress=progress)


# ----------------------------------------------------------------------
# Memory-Safe Session Cache (max 1 heavy >30 MB model in RAM at once)
# ----------------------------------------------------------------------
def _build_ort_session(model_path_str: str):
    """Build a CPU-friendly ONNX session without oversubscribing small laptops."""
    opts = ort.SessionOptions()
    cpu_count = os.cpu_count() or 2

    # The target laptop is a low-core CPU. Two intra-op workers are a safer
    # default than allowing several ONNX workers to compete with OpenCV.
    opts.intra_op_num_threads = max(1, min(2, cpu_count))
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    # Extended optimizations retain the important graph rewrites while avoiding
    # the extra layout-optimization startup cost on low-memory CPU laptops.
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    opts.enable_mem_pattern = True
    opts.enable_cpu_mem_arena = True

    # Prevent idle ONNX workers from continuously spinning and consuming CPU.
    try:
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
    except Exception:
        pass

    return ort.InferenceSession(
        model_path_str,
        sess_options=opts,
        providers=_available_providers(),
    )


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
            f"NAFNet model ({DEBLUR_MODEL['file']}) is missing from {config.MODELS_DIR}."
        )
    return _get_cached_session(str(path), heavy=True)


def _get_face_session(face_model: str = "GFPGAN v1.4"):
    if not ml_available():
        raise RuntimeError(INSTALL_HINT)
    if "CodeFormer" in (face_model or ""):
        path = _codeformer_path()
        if not codeformer_ready():
            raise FileNotFoundError(f"CodeFormer model ({CODEFORMER_MODEL['file']}) is missing from {config.MODELS_DIR}.")
    else:
        path = _gfpgan_path()
        if not gfpgan_ready():
            raise FileNotFoundError(f"GFPGAN model ({GFPGAN_MODEL['file']}) is missing from {config.MODELS_DIR}.")
    return _get_cached_session(str(path), heavy=True)


# ----------------------------------------------------------------------
# Tiled NAFNet AI Deblurring
# ----------------------------------------------------------------------
def ai_deblur(bgr, strength=0.88, progress=None, cancel_check=None):
    """Run NAFNet without distorting the source aspect ratio."""
    if not isinstance(bgr, np.ndarray) or bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.size == 0:
        raise ValueError("Expected a valid BGR image.")

    session = _get_deblur_session()
    try:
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
            src = cv2.resize(
                bgr,
                (max(1, int(round(w * r))), max(1, int(round(h * r)))),
                interpolation=cv2.INTER_AREA,
            )

        sh, sw = src.shape[:2]

        if fixed_hw:
            # Letterbox instead of stretching: preserve faces and object geometry
            # when the model's fixed input aspect ratio differs from the photo.
            fh, fw = int(inp_shape[2]), int(inp_shape[3])
            if cancel_check is not None and cancel_check():
                raise InterruptedError("AI deblurring cancelled by user.")
            fit = min(fw / float(sw), fh / float(sh))
            rw = max(1, min(fw, int(round(sw * fit))))
            rh = max(1, min(fh, int(round(sh * fit))))
            resized = cv2.resize(
                src,
                (rw, rh),
                interpolation=cv2.INTER_AREA if fit < 1.0 else cv2.INTER_CUBIC,
            )
            left = (fw - rw) // 2
            top = (fh - rh) // 2
            right = fw - rw - left
            bottom = fh - rh - top
            if left or top or right or bottom:
                resized = cv2.copyMakeBorder(
                    resized, top, bottom, left, right, cv2.BORDER_REFLECT_101
                )

            if progress is not None:
                progress(0.25, 1, 2)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None, ...])
            pred = session.run([out_name], {inp_name: tensor})[0]
            pred = np.nan_to_num(
                pred[0].transpose(1, 2, 0), nan=0.0, posinf=1.0, neginf=0.0
            )
            pred = np.clip(pred, 0.0, 1.0)
            # Be defensive if an exported model returns a spatial size different
            # from its input tensor; restore the expected model canvas first.
            if pred.shape[:2] != (fh, fw):
                pred = cv2.resize(pred, (fw, fh), interpolation=cv2.INTER_CUBIC)
            pred_u8 = np.rint(pred * 255.0).astype(np.uint8)
            pred_bgr = cv2.cvtColor(pred_u8, cv2.COLOR_RGB2BGR)
            # Remove the letterbox and return to the original working dimensions.
            pred_crop = pred_bgr[top:top + rh, left:left + rw]
            out = cv2.resize(
                pred_crop, (sw, sh), interpolation=cv2.INTER_LANCZOS4
            )
            if progress is not None:
                progress(1.0, 2, 2)
            del resized, rgb, tensor, pred, pred_u8, pred_bgr, pred_crop
        else:
            tile = max(32, int(DEBLUR_MODEL["tile"]))
            pad = max(0, int(DEBLUR_MODEL["pad"]))
            out = np.empty_like(src, dtype=np.uint8)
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
                    # NAFNet's encoder downsamples repeatedly. Very small edge
                    # tiles padded only to 32px can collapse to zero spatial
                    # dimensions in deeper encoder stages on some ONNX exports.
                    # Keep both dimensions >=128 and divisible by 32.
                    min_model_side = 128
                    target_h = max(min_model_side, ((ph + 31) // 32) * 32)
                    target_w = max(min_model_side, ((pw + 31) // 32) * 32)
                    pad_h = target_h - ph
                    pad_w = target_w - pw
                    if pad_h or pad_w:
                        border_mode = (
                            cv2.BORDER_REFLECT_101 if ph > 1 and pw > 1
                            else cv2.BORDER_REPLICATE
                        )
                        piece_p = cv2.copyMakeBorder(
                            piece, 0, pad_h, 0, pad_w, border_mode
                        )
                    else:
                        piece_p = piece

                    rgb = cv2.cvtColor(piece_p, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                    tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None, ...])
                    pred = session.run([out_name], {inp_name: tensor})[0]
                    pred = np.nan_to_num(
                        pred[0].transpose(1, 2, 0), nan=0.0, posinf=1.0, neginf=0.0
                    )
                    if pred.shape[:2] != piece_p.shape[:2]:
                        pred = cv2.resize(
                            pred, (piece_p.shape[1], piece_p.shape[0]),
                            interpolation=cv2.INTER_CUBIC,
                        )
                    pred_u8 = np.rint(np.clip(pred[:ph, :pw], 0.0, 1.0) * 255.0).astype(np.uint8)
                    pred_bgr = cv2.cvtColor(pred_u8, cv2.COLOR_RGB2BGR)

                    cy, cx = y - y0, x - x0
                    th, tw = min(tile, sh - y), min(tile, sw - x)
                    out[y:y + th, x:x + tw] = pred_bgr[cy:cy + th, cx:cx + tw]

                    done += 1
                    if progress is not None:
                        progress(done / total, done, total)
                    del piece, piece_p, rgb, tensor, pred, pred_u8, pred_bgr

        if out.shape[:2] != (h, w):
            out = cv2.resize(out, (w, h), interpolation=cv2.INTER_LANCZOS4)

        alpha = float(np.clip(strength, 0.0, 1.0))
        if alpha < 0.99:
            out = cv2.addWeighted(out, alpha, bgr, 1.0 - alpha, 0)
        return np.ascontiguousarray(out)
    finally:
        del session
        gc.collect()


# ----------------------------------------------------------------------
# Tiled Real-ESRGAN Super-Resolution
# ----------------------------------------------------------------------
def _run_tile(session, tile_bgr):
    """Run one Real-ESRGAN tile and validate its expected 4x output."""
    if (
        not isinstance(tile_bgr, np.ndarray)
        or tile_bgr.ndim != 3
        or tile_bgr.shape[2] != 3
        or tile_bgr.size == 0
        or tile_bgr.dtype != np.uint8
    ):
        raise ValueError("Real-ESRGAN tile must be a non-empty uint8 BGR image.")

    rgb = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2RGB)
    x = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None, ...], dtype=np.float32)
    x *= (1.0 / 255.0)

    try:
        inp_name = session.get_inputs()[0].name
        out_name = session.get_outputs()[0].name
        result = session.run([out_name], {inp_name: x})[0]
    finally:
        del x, rgb

    if not isinstance(result, np.ndarray) or result.ndim != 4 or result.shape[0] != 1 or result.shape[1] != 3:
        raise RuntimeError("Real-ESRGAN returned an unexpected output tensor shape.")

    expected_h = tile_bgr.shape[0] * SCALE
    expected_w = tile_bgr.shape[1] * SCALE
    if result.shape[2:] != (expected_h, expected_w):
        raise RuntimeError(
            "Real-ESRGAN output size does not match the expected 4x tile dimensions "
            f"(got {result.shape[3]}x{result.shape[2]}, expected {expected_w}x{expected_h})."
        )

    result = result[0].transpose(1, 2, 0)
    np.nan_to_num(result, copy=False, nan=0.0, posinf=1.0, neginf=0.0)
    np.clip(result, 0.0, 1.0, out=result)
    result *= 255.0
    out = np.rint(result).astype(np.uint8)
    del result
    return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)


def _available_memory_mb():
    """Return currently available physical memory when psutil is installed."""
    try:
        import psutil
        return max(0, int(psutil.virtual_memory().available // (1024 * 1024)))
    except Exception:
        return None


def available_memory_mb():
    """Public, conservative RAM check used to gate optional heavy AI profiles."""
    return _available_memory_mb()


def _adaptive_tile_size(
    img, preferred_tile, professional=False, available_memory_mb=None
):
    """Choose tile sizes by image dimensions, with a memory-aware pro profile."""
    h, w = img.shape[:2]
    megapixels = (h * w) / 1_000_000.0
    preferred = max(64, int(preferred_tile))

    if professional:
        available = (
            _available_memory_mb()
            if available_memory_mb is None else max(0, int(available_memory_mb))
        )
        # Unknown memory stays conservative. More available RAM permits larger
        # tiles, reducing ONNX calls without creating a whole-image tensor.
        if available is None:
            limit = 96
        elif available < 1500:
            limit = 64
        elif available < 2800:
            limit = 96
        else:
            limit = 128

        # Tiny laptop-sized photos need only small per-tile tensors. A 128px
        # tile cuts the number of ONNX calls substantially (e.g. about 110
        # tiles down to 30 for a 586x673 source) without allocating a full
        # image-sized tensor, even when Windows reports limited free RAM.
        if megapixels <= 2.0:
            limit = max(limit, 128)
        if megapixels >= 24:
            limit = min(limit, 64)
        return min(preferred, limit)

    if megapixels >= 24:
        return min(preferred, 64)
    if megapixels >= 12:
        return min(preferred, 96)
    if megapixels >= 6:
        return min(preferred, 128)
    return preferred



def _resolve_output_size(width, height, scale, max_side=None):
    """Resolve a bounded, aspect-ratio-preserving output size for AI export."""
    if isinstance(width, bool) or isinstance(height, bool) or int(width) != width or int(height) != height:
        raise ValueError("Source dimensions must be positive integers.")
    width, height = int(width), int(height)
    if width < 1 or height < 1:
        raise ValueError("Source dimensions must be positive integers.")
    scale = float(scale)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Upscale factor must be a finite positive number.")
    limit = int(max_side if max_side is not None else config.MAX_OUTPUT_SIDE)
    if limit < 1:
        raise ValueError("Maximum output side must be a positive integer.")
    effective_scale = min(scale, limit / float(max(width, height)))
    output = (
        max(1, int(round(width * effective_scale))),
        max(1, int(round(height * effective_scale))),
    )
    return output, effective_scale, effective_scale < scale - 1e-9


def _run_tiled(
    session, img, tile, pad, progress=None, cancel_check=None, output_size=None,
    professional_optimization=False, diagnostics=None, available_memory_mb=None,
):
    """Run overlapping AI tiles directly into the requested output canvas.

    output_size is (width, height). Omitting it retains the original 4x result.
    The model predicts 4x per tile, but smaller outputs no longer require a
    full 4x intermediate image.
    """
    if (
        not isinstance(img, np.ndarray)
        or img.ndim != 3
        or img.shape[2] != 3
        or img.size == 0
        or img.dtype != np.uint8
    ):
        raise ValueError("Real-ESRGAN input must be a non-empty uint8 BGR image.")

    tile = int(tile)
    if tile < 1:
        raise ValueError("Real-ESRGAN tile size must be at least 1 pixel.")
    tile = _adaptive_tile_size(
        img,
        tile,
        professional=professional_optimization,
        available_memory_mb=available_memory_mb,
    )
    pad = int(pad)
    if pad < 0:
        raise ValueError("Real-ESRGAN tile padding cannot be negative.")

    h, w = img.shape[:2]
    if output_size is None:
        out_w, out_h = w * SCALE, h * SCALE
    else:
        if (
            not isinstance(output_size, (tuple, list))
            or len(output_size) != 2
            or any(isinstance(v, bool) or int(v) != v or int(v) < 1 for v in output_size)
        ):
            raise ValueError("output_size must contain positive integer (width, height).")
        out_w, out_h = int(output_size[0]), int(output_size[1])

    out = np.empty((out_h, out_w, 3), dtype=np.uint8)
    total_tiles = max(1, ((h + tile - 1) // tile) * ((w + tile - 1) // tile))
    done_tiles = 0
    inference_started = time.perf_counter()
    if diagnostics is not None:
        diagnostics["selected_tile_size"] = tile
        diagnostics["tile_count"] = total_tiles
        diagnostics["available_memory_mb"] = available_memory_mb

    for y in range(0, h, tile):
        for x in range(0, w, tile):
            if cancel_check is not None and cancel_check():
                raise InterruptedError("AI enhancement cancelled by user.")

            y0, x0 = max(0, y - pad), max(0, x - pad)
            y1, x1 = min(h, y + tile + pad), min(w, x + tile + pad)
            piece = np.ascontiguousarray(img[y0:y1, x0:x1])
            up = None
            core = None
            try:
                up = _run_tile(session, piece)
                cy, cx = (y - y0) * SCALE, (x - x0) * SCALE
                core_h, core_w = min(tile, h - y), min(tile, w - x)
                core = up[cy:cy + core_h * SCALE, cx:cx + core_w * SCALE]

                dx0 = int(round(x * out_w / w))
                dx1 = int(round((x + core_w) * out_w / w))
                dy0 = int(round(y * out_h / h))
                dy1 = int(round((y + core_h) * out_h / h))
                if core.shape[1] != dx1 - dx0 or core.shape[0] != dy1 - dy0:
                    interpolation = (
                        cv2.INTER_AREA
                        if (dx1 - dx0) < core.shape[1] or (dy1 - dy0) < core.shape[0]
                        else cv2.INTER_LANCZOS4
                    )
                    core = cv2.resize(core, (dx1 - dx0, dy1 - dy0), interpolation=interpolation)
                out[dy0:dy1, dx0:dx1] = core
            finally:
                # Drop tile views before the next inference so the previous
                # model output buffer cannot linger through the next tile.
                del piece, core
                if up is not None:
                    del up

            done_tiles += 1
            if progress is not None:
                progress(done_tiles / total_tiles, done_tiles, total_tiles)

    if diagnostics is not None:
        diagnostics["tile_inference_seconds"] = time.perf_counter() - inference_started

    return out


# ----------------------------------------------------------------------
# Stage 2: YuNet 5-Point Landmark Alignment + GFPGAN / CodeFormer
# ----------------------------------------------------------------------
def _detect_faces_with_landmarks(bgr):
    """
    Detect faces & 5 facial landmarks [rEye, lEye, nose, rMouth, lMouth] using
    YuNet ONNX (~233 KB, works with caps, shadows, and tilted faces).
    Falls back to multi-cascade Haar bounding boxes if YuNet cannot be fetched.
    Returns list of (bbox_xywh, landmarks_5x2_or_None).
    """
    H, W = bgr.shape[:2]
    r = 900.0 / max(H, W)
    small = cv2.resize(bgr, None, fx=r, fy=r, interpolation=cv2.INTER_AREA) if r < 1 else bgr
    r = min(r, 1.0)
    sh, sw = small.shape[:2]

    try:
        global _yunet_detector
        yunet_path = download_yunet_model()
        with _yunet_detector_lock:
            if _yunet_detector is None:
                _yunet_detector = cv2.FaceDetectorYN.create(
                    str(yunet_path), "", (sw, sh), 0.45, 0.30, 5000
                )
            _yunet_detector.setInputSize((sw, sh))
            _, raw_faces = _yunet_detector.detect(small)
        if raw_faces is not None and len(raw_faces) > 0:
            results = []
            for row in raw_faces:
                bx, by, bw, bh = [float(v) / r for v in row[0:4]]
                pts = row[4:14].reshape(5, 2).astype(np.float32) / float(r)
                # Ensure viewer-left eye precedes viewer-right eye
                if pts[0, 0] > pts[1, 0]:
                    pts[[0, 1]] = pts[[1, 0]]
                    pts[[3, 4]] = pts[[4, 3]]
                results.append(((int(bx), int(by), int(bw), int(bh)), pts))
            return results
    except Exception:
        pass

    # Fallback: multi-cascade Haar without landmarks
    gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
    min_sz = (max(36, int(sw * 0.05)),) * 2
    for neighbors in (4, 2):
        for cname in (
            "haarcascade_frontalface_default.xml",
            "haarcascade_frontalface_alt2.xml",
            "haarcascade_frontalface_alt.xml",
        ):
            with _haar_cascade_lock:
                cascade = _haar_cascades.get(cname)
                if cascade is None:
                    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + cname)
                    _haar_cascades[cname] = cascade
            if cascade.empty():
                continue
            found = cascade.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=neighbors, minSize=min_sz)
            if len(found) > 0:
                return [
                    ((int(fx / r), int(fy / r), int(fw / r), int(fh / r)), None)
                    for (fx, fy, fw, fh) in found
                ]
    return []


def _restore_faces_stage2(bgr, face_model="GFPGAN v1.4", blend_strength=FACE_BLEND, fidelity=0.70):
    """
    Stage 2 Face Restoration:
      1) Detect faces & 5-point landmarks via YuNet
      2) Affine-align each face to FFHQ 512x512 template
      3) Run GFPGAN v1.4 or CodeFormer ONNX
      4) Inverse-warp back and blend strictly inside a feathered face mask
    """
    detections = _detect_faces_with_landmarks(bgr)
    if not detections:
        return bgr, 0, 0

    H, W = bgr.shape[:2]
    session = _get_face_session(face_model)
    inputs = session.get_inputs()
    inp_name = inputs[0].name
    out_name = session.get_outputs()[0].name

    blend_cap = float(np.clip(blend_strength, 0.20, 0.90))
    out_img = bgr.copy()
    restored_count = 0

    # Pre-build smooth 512x512 border-safe mask (zero square edges)
    mask_512 = np.zeros((512, 512), dtype=np.float32)
    mask_512[26:486, 26:486] = blend_cap
    mask_512 = cv2.GaussianBlur(mask_512, (41, 41), 0)

    for (x, y, w, h), landmarks in detections:
        if landmarks is not None:
            M, _ = cv2.estimateAffinePartial2D(landmarks, _FFHQ_512, method=cv2.LMEDS)
            if M is not None:
                aligned_bgr = cv2.warpAffine(
                    out_img, M, (512, 512), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101
                )
            else:
                landmarks = None

        if landmarks is None:
            pad = int(0.38 * max(w, h))
            x0, y0 = max(0, x - pad), max(0, y - pad)
            x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
            roi = out_img[y0:y1, x0:x1]
            if roi.size == 0 or roi.shape[0] < 32 or roi.shape[1] < 32:
                continue
            aligned_bgr = cv2.resize(roi, (512, 512), interpolation=cv2.INTER_CUBIC)

        rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = ((rgb - 0.5) / 0.5).transpose(2, 0, 1)[None, ...].astype(np.float32)

        feed = {inp_name: tensor}
        if len(inputs) > 1:
            w_meta = inputs[1]
            w_dtype = np.float64 if "double" in w_meta.type else np.float32
            w_val = float(np.clip(fidelity, 0.0, 1.0))
            feed[w_meta.name] = (
                np.array([w_val], dtype=w_dtype) if len(w_meta.shape) == 1 else np.array(w_val, dtype=w_dtype)
            )

        pred = session.run([out_name], feed)[0]
        pred = np.transpose(pred[0], (1, 2, 0))
        pred = np.nan_to_num(pred, nan=0.0, posinf=1.0, neginf=-1.0)
        pred = np.clip((pred + 1.0) * 0.5, 0.0, 1.0)
        pred_bgr = cv2.cvtColor((pred * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2BGR)

        if landmarks is not None and M is not None:
            # Warp only the transformed face bounds, not a full-resolution
            # frame-sized face and mask. This substantially lowers peak RAM.
            M_inv = cv2.invertAffineTransform(M)
            corners = np.array(
                [[[0.0, 0.0], [511.0, 0.0], [511.0, 511.0], [0.0, 511.0]]],
                dtype=np.float32,
            )
            dst_corners = cv2.transform(corners, M_inv)[0]
            rx0 = max(0, int(np.floor(dst_corners[:, 0].min())))
            ry0 = max(0, int(np.floor(dst_corners[:, 1].min())))
            rx1 = min(W, int(np.ceil(dst_corners[:, 0].max())) + 1)
            ry1 = min(H, int(np.ceil(dst_corners[:, 1].max())) + 1)

            if rx1 > rx0 and ry1 > ry0:
                local_M = M_inv.copy()
                local_M[0, 2] -= rx0
                local_M[1, 2] -= ry0
                roi_size = (rx1 - rx0, ry1 - ry0)
                warped_face = cv2.warpAffine(
                    pred_bgr, local_M, roi_size,
                    flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT,
                )
                warped_mask = cv2.warpAffine(
                    mask_512, local_M, roi_size,
                    flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                )
                np.clip(warped_mask, 0.0, 1.0, out=warped_mask)
                roi = out_img[ry0:ry1, rx0:rx1]
                blended_roi = cv2.blendLinear(
                    roi, warped_face, 1.0 - warped_mask, warped_mask
                )
                out_img[ry0:ry1, rx0:rx1] = blended_roi
                del warped_face, warped_mask, blended_roi
        else:
            pred_roi = cv2.resize(pred_bgr, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_LANCZOS4)
            em = np.zeros(roi.shape[:2], dtype=np.float32)
            cv2.ellipse(
                em,
                (roi.shape[1] // 2, roi.shape[0] // 2),
                (max(1, int(roi.shape[1] * 0.42)), max(1, int(roi.shape[0] * 0.46))),
                0, 0, 360, blend_cap, -1,
            )
            k = max(5, (int(0.20 * max(roi.shape[:2])) | 1))
            em = cv2.GaussianBlur(em, (k, k), 0)
            blended_roi = cv2.blendLinear(roi, pred_roi, 1.0 - em, em)
            out_img[y0:y1, x0:x1] = blended_roi
            del pred_roi, em, blended_roi

        restored_count += 1

    del session
    gc.collect()
    return out_img, len(detections), restored_count


# ----------------------------------------------------------------------
# Unified Two-Stage Public AI Restoration Pipeline
# ----------------------------------------------------------------------
def _adaptive_ai_blend_strength(source):
    """
    Select a conservative AI weight from source-image edge detail.

    Sharper sources retain more of the original; softer sources rely slightly
    more on AI reconstruction. This inexpensive heuristic is bounded and does
    not detect faces or guarantee identity preservation.
    """
    if (
        not isinstance(source, np.ndarray)
        or source.ndim != 3
        or source.shape[2] != 3
        or source.size == 0
        or source.dtype != np.uint8
    ):
        raise ValueError("Source must be a non-empty uint8 BGR image.")

    h, w = source.shape[:2]
    if min(h, w) < 3:
        return AI_BLEND_MAX

    gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
    step = max(1, int(np.ceil(max(h, w) / 512.0)))
    sample = gray[::step, ::step]
    detail_variance = float(cv2.Laplacian(sample, cv2.CV_32F).var())
    detail_score = float(
        np.clip(np.log1p(max(0.0, detail_variance)) / np.log1p(400.0), 0.0, 1.0)
    )
    # Range: 0.86 for high-detail sources through 0.92 for very soft sources.
    return float(
        np.clip(
            AI_BLEND + (0.5 - detail_score) * 0.08,
            AI_BLEND_MIN,
            AI_BLEND_MAX,
        )
    )


FACE_PROTECTION_BLEND = 0.55


def _build_face_protection_mask(source, output_size=None, detections=None):
    """Build a feathered mask around detected faces for conservative Stage 1 blending.

    The mask is derived from the original input, then scaled to the final output
    dimensions. It does not run face reconstruction or alter facial geometry.
    """
    if (
        not isinstance(source, np.ndarray)
        or source.ndim != 3
        or source.shape[2] != 3
        or source.size == 0
        or source.dtype != np.uint8
    ):
        raise ValueError("Face-mask source must be a non-empty uint8 BGR image.")

    src_h, src_w = source.shape[:2]
    if output_size is None:
        out_w, out_h = src_w, src_h
    else:
        if (
            not isinstance(output_size, (tuple, list))
            or len(output_size) != 2
            or int(output_size[0]) < 1
            or int(output_size[1]) < 1
        ):
            raise ValueError("Face-mask output_size must be (width, height) with positive dimensions.")
        out_w, out_h = int(output_size[0]), int(output_size[1])

    if detections is None:
        detections = _detect_faces_with_landmarks(source)
    if not detections:
        return None, 0

    sx, sy = out_w / float(src_w), out_h / float(src_h)
    mask = np.zeros((out_h, out_w), dtype=np.uint8)
    count = 0

    for detection in detections:
        try:
            (x, y, width, height), _landmarks = detection
            x, y, width, height = int(x), int(y), int(width), int(height)
        except (TypeError, ValueError):
            continue
        if width < 2 or height < 2:
            continue

        # Clip detector boxes to the real source bounds before scaling. This
        # prevents off-image detections from creating misleading protected
        # regions and keeps the mask geometry stable at image edges.
        x0 = max(0, min(src_w, x))
        y0 = max(0, min(src_h, y))
        x1 = max(0, min(src_w, x + width))
        y1 = max(0, min(src_h, y + height))
        clipped_w, clipped_h = x1 - x0, y1 - y0
        if clipped_w < 2 or clipped_h < 2:
            continue

        center = (
            int(round((x0 + clipped_w * 0.5) * sx)),
            int(round((y0 + clipped_h * 0.5) * sy)),
        )
        # Expand beyond the clipped face box to protect the jawline and nearby
        # identity cues, while keeping the mask away from most surrounding detail.
        axes = (
            max(1, int(round(clipped_w * sx * 0.72))),
            max(1, int(round(clipped_h * sy * 0.78))),
        )
        cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1, lineType=cv2.LINE_AA)
        count += 1

    if count == 0 or not np.any(mask):
        return None, 0

    # Feather boundaries so the protected region blends naturally into hair,
    # neck, clothing, and background instead of creating a visible oval edge.
    blur_side = min(31, min(out_h, out_w))
    if blur_side % 2 == 0:
        blur_side -= 1
    if blur_side >= 3:
        mask = cv2.GaussianBlur(mask, (blur_side, blur_side), 0)
    return mask, count


def _blend_ai_with_source(
    ai, base, blend=AI_BLEND, face_mask=None, face_blend=FACE_PROTECTION_BLEND
):
    """Blend AI output with source; use a lower AI weight inside protected face regions."""
    if (
        not isinstance(ai, np.ndarray) or not isinstance(base, np.ndarray)
        or ai.ndim != 3 or base.ndim != 3
        or ai.shape != base.shape or ai.shape[2] != 3
        or ai.dtype != np.uint8 or base.dtype != np.uint8
    ):
        raise ValueError("AI output and source must be matching uint8 BGR images.")
    amount = float(blend)
    if not np.isfinite(amount):
        raise ValueError("AI blend strength must be a finite number.")
    amount = float(np.clip(amount, 0.0, 1.0))

    if face_mask is None:
        return cv2.addWeighted(ai, amount, base, 1.0 - amount, 0)
    if (
        not isinstance(face_mask, np.ndarray)
        or face_mask.ndim != 2
        or face_mask.shape != ai.shape[:2]
        or face_mask.dtype != np.uint8
    ):
        raise ValueError("Face protection mask must be a matching uint8 single-channel image.")

    protected_amount = float(face_blend)
    if not np.isfinite(protected_amount):
        raise ValueError("Face blend strength must be a finite number.")
    protected_amount = float(np.clip(protected_amount, 0.0, amount))

    out = cv2.addWeighted(ai, amount, base, 1.0 - amount, 0)
    points = cv2.findNonZero(face_mask)
    if points is None:
        return out

    x, y, width, height = cv2.boundingRect(points)
    mask_roi = face_mask[y:y + height, x:x + width].astype(np.float32) / 255.0
    ai_weight = amount + (protected_amount - amount) * mask_roi
    base_weight = 1.0 - ai_weight
    blended_roi = cv2.blendLinear(
        ai[y:y + height, x:x + width],
        base[y:y + height, x:x + width],
        ai_weight,
        base_weight,
    )
    out[y:y + height, x:x + width] = blended_roi
    return out

def ml_upscale_detailed(
    bgr,
    scale=4.0,
    model_name=None,
    face_restore=False,
    face_strength=FACE_BLEND,
    face_model="GFPGAN v1.4",
    fidelity=0.70,
    deblur=False,
    progress=None,
    cancel_check=None,
    face_protection_blend=None,
    professional_optimization=False,
    tile_size=None,
    ai_blend_strength=None,
):
    """
    Stage 1: Optional NAFNet Deblur -> Real-ESRGAN Super-Resolution
    Stage 2: Optional YuNet 5-Point Aligned GFPGAN / CodeFormer Face Restoration
    Returns (enhanced_bgr, metadata_dict).
    """
    if not isinstance(bgr, np.ndarray) or bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.size == 0:
        raise ValueError("Expected a valid BGR image.")

    t0 = time.time()
    scale = float(scale)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Upscale factor must be a finite positive number.")
    info = _info(model_name)
    h, w = bgr.shape[:2]

    # Resolve 1x/2x/4x output once, preserving aspect ratio and enforcing
    # the configured longest-side cap before allocating the output canvas.
    target, eff_scale, output_capped = _resolve_output_size(
        w, h, scale, max_side=config.MAX_OUTPUT_SIDE
    )

    work = bgr
    deblur_used = False
    deblur_note = None
    if deblur:
        if deblur_ready():
            try:
                work = ai_deblur(work, strength=0.88, progress=progress, cancel_check=cancel_check)
                deblur_used = True
            except Exception as exc:
                # A deblur-model issue must not cancel the entire restoration.
                # Continue with Real-ESRGAN on the original image instead.
                work = bgr
                deblur_note = (
                    "NAFNet deblurring could not run; continuing with Real-ESRGAN "
                    f"super-resolution. Details: {exc}"
                )
        else:
            deblur_note = (
                f"Optional NAFNet deblur model ({DEBLUR_MODEL['file']}) is not installed in models/; "
                "proceeding with Real-ESRGAN super-resolution."
            )

    available_memory_mb = (
        _available_memory_mb() if professional_optimization else None
    )
    model_load_started = time.perf_counter()
    session = _get_session(model_name)
    model_load_seconds = time.perf_counter() - model_load_started
    tile_diagnostics = {} if professional_optimization else None

    # Tiled inference can now consume the original-resolution source directly.
    # Adaptive tile sizing, rather than whole-image downscaling, controls the
    # model's per-inference memory footprint.
    src = work
    if tile_size is not None:
        if isinstance(tile_size, bool) or not isinstance(tile_size, (int, np.integer)):
            raise ValueError("tile_size must be an integer between 64 and 512.")
        if not 64 <= int(tile_size) <= 512:
            raise ValueError("tile_size must be an integer between 64 and 512.")
        selected_tile = int(tile_size)
    else:
        selected_tile = info["tile"]

    ai = _run_tiled(
        session,
        src,
        selected_tile,
        info["pad"],
        progress=progress,
        cancel_check=cancel_check,
        output_size=target,
        professional_optimization=professional_optimization,
        diagnostics=tile_diagnostics,
        available_memory_mb=available_memory_mb,
    )

    del session, src
    gc.collect()

    if target == (w, h):
        base = work
    else:
        interpolation = (
            cv2.INTER_AREA
            if target[0] < w or target[1] < h
            else cv2.INTER_LANCZOS4
        )
        base = cv2.resize(work, target, interpolation=interpolation)
    blend_strength = (
        _adaptive_ai_blend_strength(work)
        if ai_blend_strength is None
        else float(np.clip(ai_blend_strength, 0.45, 0.96))
    )

    # Protect facial identity cues during ordinary Stage 1 enhancement. Detection
    # runs on the original input, never on AI-generated pixels; when no face is
    # confidently detected, the existing global blend remains unchanged.
    face_protection_mask = None
    stage1_faces_detected = 0
    try:
        face_protection_mask, stage1_faces_detected = _build_face_protection_mask(
            bgr, output_size=target
        )
    except Exception:
        # Face detection is an optional safety enhancement, not a reason to fail
        # an otherwise valid image-restoration run.
        face_protection_mask = None
        stage1_faces_detected = 0

    effective_face_blend = (
        FACE_PROTECTION_BLEND
        if face_protection_blend is None
        else float(np.clip(face_protection_blend, 0.0, blend_strength))
    )
    out = np.ascontiguousarray(
        _blend_ai_with_source(
            ai,
            base,
            blend=blend_strength,
            face_mask=face_protection_mask,
            face_blend=effective_face_blend,
        )
    )
    del face_protection_mask

    # Measure pixel changes with OpenCV to avoid two full-size float32 copies.
    stage1_diff = float(np.mean(cv2.absdiff(out, base)))

    faces_detected = 0
    faces_restored = 0
    face_note = None
    face_diff = 0.0
    if face_restore:
        if face_model_ready(face_model):
            pre_face = out
            try:
                out, faces_detected, faces_restored = _restore_faces_stage2(
                    out,
                    face_model=face_model,
                    blend_strength=face_strength,
                    fidelity=fidelity,
                )
                if faces_restored > 0:
                    face_diff = float(np.mean(cv2.absdiff(out, pre_face)))
                elif faces_detected == 0:
                    face_note = "No clear face detected for Stage 2 face restoration; Stage 1 Real-ESRGAN applied."
            except Exception as exc:
                # Face restoration is optional. Keep the completed Stage 1
                # result if the separate face model or its inference fails.
                out = pre_face
                faces_detected = 0
                faces_restored = 0
                face_note = (
                    "Optional Stage 2 face restoration failed; Stage 1 output was retained. "
                    f"Details: {exc}"
                )
        else:
            fname = CODEFORMER_MODEL["file"] if "CodeFormer" in (face_model or "") else GFPGAN_MODEL["file"]
            face_note = f"Face restoration model ({fname}) is not installed in models/; Stage 1 completed without Stage 2."

    total_diff = float(np.mean(cv2.absdiff(out, base)))

    # Conservative estimate of simultaneously retained image buffers around
    # the blend/finalization stage. This excludes ONNX session weights and
    # model-internal activations, so it is not a total process-RAM measurement.
    image_buffer_bytes_estimate = int(
        ai.nbytes + base.nbytes + work.nbytes + out.nbytes
    )

    del ai, base, work
    gc.collect()

    meta = {
        "model_label": model_name or DEFAULT_MODEL,
        "model_file": info["file"],
        "professional_optimization": bool(professional_optimization),
        "selected_tile_size": (
            tile_diagnostics.get("selected_tile_size")
            if tile_diagnostics is not None
            else _adaptive_tile_size(bgr, info["tile"], professional=False)
        ),
        "tile_count": (
            tile_diagnostics.get("tile_count") if tile_diagnostics is not None else None
        ),
        "tile_inference_seconds": (
            round(tile_diagnostics.get("tile_inference_seconds", 0.0), 3)
            if tile_diagnostics is not None else None
        ),
        "model_load_seconds": (
            round(model_load_seconds, 3) if professional_optimization else None
        ),
        "professional_available_memory_mb": available_memory_mb,
        "ort_intra_op_threads": (
            max(1, min(2, os.cpu_count() or 2)) if professional_optimization else None
        ),
        "deblur_used": deblur_used,
        "deblur_note": deblur_note,
        "face_model": face_model if faces_restored > 0 else None,
        "faces_detected": faces_detected,
        "faces_restored": faces_restored,
        "gfpgan_note": face_note,
        "ai_blend": round(blend_strength, 3),
        "stage1_faces_protected": stage1_faces_detected,
        "stage1_face_blend": round(effective_face_blend, 3),
        "stage1_pixel_diff": round(stage1_diff, 2),
        "stage2_pixel_diff": round(face_diff, 2),
        "total_pixel_diff": round(total_diff, 2),
        "orig_size": (w, h),
        "output_size": (out.shape[1], out.shape[0]),
        "requested_scale": scale,
        "effective_scale": round(eff_scale, 4),
        "output_capped": bool(output_capped),
        "output_megapixels": round((out.shape[1] * out.shape[0]) / 1_000_000.0, 4),
        "output_bytes": int(out.nbytes),
        "image_buffer_bytes_estimate": image_buffer_bytes_estimate,
        "memory_estimate_note": (
            "Image-buffer estimate only; excludes ONNX model weights, runtime "
            "activations, Python objects, and Streamlit viewer copies."
        ),
        "elapsed": time.time() - t0,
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

    print("Downloading YuNet face detector (~0.23 MB)...")
    print("Ready:", download_yunet_model())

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

    if "--codeformer" in sys.argv:
        print("Downloading optional codeformer.onnx (~377 MB)...")
        cp = download_codeformer_model(progress=lambda f: print(f"  {f * 100:5.1f}%", end="\r"))
        print("\nCodeFormer ready:", cp)