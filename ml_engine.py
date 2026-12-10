"""
NEXORA Smart Image Lab - ml_engine.py
Optimized for Intel Core i5-7300U (2 physical cores, 8 GB RAM) & Cloud:
- Fast Real-ESRGAN (max_side=640, tile=320 -> ~2 tiles on portraits)
- Physical-core threading (2 threads) & low-RAM arena policy on heavy (>50 MB) models
- Fixed 512x512 NAFNet deblurring & FFHQ-aligned GFPGAN face restoration
"""
from collections import OrderedDict
import gc
import math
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

MODELS = {
    "Fast (recommended for laptops)": {
        "file": "realesr-general-x4v3.onnx",
        "urls": [
            HF + "relax123666/clearpic-models/resolve/main/realesr-general-x4v3.onnx",
        ],
        "min_mb": 1.0,
        "size_mb": 5,
        "max_side": 640,
        "tile": 320,
        "pad": 12,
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
        "max_side": 512,
        "tile": 256,
        "pad": 12,
        "heavy": True,
    },
}
DEFAULT_MODEL = "Fast (recommended for laptops)"

DEBLUR_MODEL = {
    "file": "deblurring_nafnet_2025may.onnx",
    "urls": [
        HF + "opencv/deblurring_nafnet/resolve/main/deblurring_nafnet_2025may.onnx",
    ],
    "min_mb": 60.0,
    "size_mb": 92,
    "max_side": 512,
    "tile": 512,
    "pad": 0,
    "fixed_size": 512,
    "heavy": True,
}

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
AI_BLEND = 0.90
FACE_BLEND = 0.72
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


def ai_status(model_name=None) -> dict:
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
        "deblur_ready": deblur_ready(),
        "gfpgan_ready": gfpgan_ready(),
        "error": error,
        "note": note,
        "model": _info(model_name)["file"],
        "model_path": str(_model_path(model_name)),
        "providers": providers,
        "device": accel,
    }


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


def _build_ort_session(model_path_str: str, heavy: bool = False):
    opts = ort.SessionOptions()
    # Physical cores only (2 on i5-7300U) avoids Hyper-Threading slowdown
    logical = os.cpu_count() or 2
    phys = max(1, min(4, logical // 2 if logical >= 4 else logical))
    opts.intra_op_num_threads = phys
    opts.inter_op_num_threads = 1
    if heavy:
        # Fast load & low RAM footprint on 8 GB laptops (no 20s graph-opt or arena hoarding)
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        opts.enable_mem_pattern = False
        opts.enable_cpu_mem_arena = False
    else:
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.enable_mem_pattern = True
        opts.enable_cpu_mem_arena = True
    return ort.InferenceSession(model_path_str, sess_options=opts, providers=_available_providers())


def _get_cached_session(model_path_str: str, heavy: bool):
    with _lock:
        if not heavy:
            if model_path_str not in _light_sessions:
                _light_sessions[model_path_str] = _build_ort_session(model_path_str, heavy=False)
            return _light_sessions[model_path_str]

        if model_path_str in _heavy_sessions:
            _heavy_sessions.move_to_end(model_path_str)
            return _heavy_sessions[model_path_str]

        while len(_heavy_sessions) >= 1:
            _, old_sess = _heavy_sessions.popitem(last=False)
            del old_sess
            gc.collect()

        sess = _build_ort_session(model_path_str, heavy=True)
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
            f"NAFNet deblurring model not found at {path}. "
            f"Download {DEBLUR_MODEL['file']} (~{DEBLUR_MODEL['size_mb']} MB) via `python ml_engine.py --deblur`."
        )
    return _get_cached_session(str(path), heavy=True)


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
    return _get_cached_session(str(path), heavy=True)


def ai_deblur(bgr, strength=0.92, progress=None, cancel_check=None):
    if not isinstance(bgr, np.ndarray) or bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.size == 0:
        raise ValueError("Expected a valid BGR image.")

    session = _get_deblur_session()
    inp_name = session.get_inputs()[0].name
    out_name = session.get_outputs()[0].name

    h, w = bgr.shape[:2]
    max_s = DEBLUR_MODEL["max_side"]
    src = bgr
    if max(h, w) > max_s:
        r = max_s / float(max(h, w))
        src = cv2.resize(bgr, (max(1, int(w * r)), max(1, int(h * r))), interpolation=cv2.INTER_AREA)

    sh, sw = src.shape[:2]
    fixed = DEBLUR_MODEL["fixed_size"]
    pad_h = max(0, fixed - sh)
    pad_w = max(0, fixed - sw)
    piece_p = cv2.copyMakeBorder(src, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE) if (pad_h or pad_w) else src[:fixed, :fixed]

    if cancel_check is not None and cancel_check():
        raise InterruptedError("AI deblurring cancelled by user.")

    rgb = cv2.cvtColor(piece_p, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = np.transpose(rgb, (2, 0, 1))[None, ...]
    pred = session.run([out_name], {inp_name: tensor})[0]
    pred = np.nan_to_num(pred[0].transpose(1, 2, 0), nan=0.0, posinf=1.0, neginf=0.0)
    pred_u8 = (np.clip(pred[:sh, :sw], 0.0, 1.0) * 255.0).round().astype(np.uint8)
    out = cv2.cvtColor(pred_u8, cv2.COLOR_RGB2BGR)

    if progress is not None:
        progress(1.0, 1, 1)

    del session
    if out.shape[:2] != (h, w):
        out = cv2.resize(out, (w, h), interpolation=cv2.INTER_LANCZOS4)

    alpha = float(np.clip(strength, 0.0, 1.0))
    if alpha < 0.99:
        out = cv2.addWeighted(out, alpha, bgr, 1.0 - alpha, 0)
    gc.collect()
    return np.ascontiguousarray(out)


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


def _nms_boxes(boxes):
    if not boxes:
        return []
    boxes = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)
    kept = []
    for (x, y, w, h) in boxes:
        cx, cy = x + w * 0.5, y + h * 0.5
        dup = False
        for (kx, ky, kw, kh) in kept:
            if abs(cx - (kx + kw * 0.5)) < max(w, kw) * 0.5 and abs(cy - (ky + kh * 0.5)) < max(h, kh) * 0.5:
                dup = True
                break
        if not dup:
            kept.append((x, y, w, h))
    return kept


def _detect_faces_for_gfpgan(bgr):
    H, W = bgr.shape[:2]
    r = 720.0 / max(H, W)
    small = cv2.resize(bgr, None, fx=r, fy=r, interpolation=cv2.INTER_AREA) if r < 1 else bgr
    r = min(r, 1.0)
    gray_raw = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray_raw, (0, 0), 1.5)
    gray_sharp = cv2.addWeighted(gray_raw, 1.8, blur, -0.8, 0)
    candidates = [cv2.equalizeHist(gray_raw), cv2.equalizeHist(gray_sharp)]

    min_sz = (max(28, int(min(small.shape[:2]) * 0.045)),) * 2
    cascades = (
        "haarcascade_frontalface_default.xml",
        "haarcascade_frontalface_alt2.xml",
        "haarcascade_frontalface_alt.xml",
    )

    found = []
    for g in candidates:
        for xml in cascades:
            c = cv2.CascadeClassifier(cv2.data.haarcascades + xml)
            if c.empty():
                continue
            dets = c.detectMultiScale(g, scaleFactor=1.06, minNeighbors=3, minSize=min_sz)
            if len(dets) > 0:
                for (fx, fy, fw, fh) in dets:
                    found.append((int(fx / r), int(fy / r), int(fw / r), int(fh / r)))
                break
        if found:
            break

    return _nms_boxes(found)


def _estimate_eye_angle(roi_bgr):
    eye_c = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")
    if eye_c.empty():
        return 0.0
    rh, rw = roi_bgr.shape[:2]
    top_gray = cv2.equalizeHist(cv2.cvtColor(roi_bgr[: int(rh * 0.65), :], cv2.COLOR_BGR2GRAY))
    eyes = eye_c.detectMultiScale(top_gray, scaleFactor=1.1, minNeighbors=3, minSize=(max(12, rw // 16), max(12, rh // 16)))
    if len(eyes) < 2:
        return 0.0
    eyes = sorted(eyes, key=lambda e: e[2] * e[3], reverse=True)[:2]
    eyes = sorted(eyes, key=lambda e: e[0])
    (x1, y1, w1, h1), (x2, y2, w2, h2) = eyes
    cx1, cy1 = x1 + w1 / 2.0, y1 + h1 / 2.0
    cx2, cy2 = x2 + w2 / 2.0, y2 + h2 / 2.0
    dx = cx2 - cx1
    if dx < rw * 0.12:
        return 0.0
    angle = math.degrees(math.atan2(cy2 - cy1, dx))
    return angle if abs(angle) <= 22.0 else 0.0


def _restore_faces_gfpgan(bgr, blend_strength=FACE_BLEND):
    faces = _detect_faces_for_gfpgan(bgr)
    if not faces:
        return bgr, 0

    H, W = bgr.shape[:2]
    session = _get_gfpgan_session()
    inp_name = session.get_inputs()[0].name
    out_name = session.get_outputs()[0].name

    blend_cap = float(np.clip(blend_strength, 0.20, 0.90))
    out_img = bgr.copy()
    restored_count = 0

    for (x, y, w, h) in faces:
        cx = x + w * 0.5
        cy = y + h * 0.44
        half = int(round(max(w, h) * 0.88))
        x0, y0 = int(round(cx - half)), int(round(cy - half))
        x1, y1 = int(round(cx + half)), int(round(cy + half))

        pl, pt = max(0, -x0), max(0, -y0)
        pr, pb = max(0, x1 - W), max(0, y1 - H)
        cx0, cy0 = max(0, x0), max(0, y0)
        cx1, cy1 = min(W, x1), min(H, y1)
        roi = out_img[cy0:cy1, cx0:cx1]
        if roi.size == 0 or roi.shape[0] < 24 or roi.shape[1] < 24:
            continue
        roi_sq = cv2.copyMakeBorder(roi, pt, pb, pl, pr, cv2.BORDER_REPLICATE) if (pl or pt or pr or pb) else roi

        sh, sw = roi_sq.shape[:2]
        angle = _estimate_eye_angle(roi_sq)
        if abs(angle) > 1.2:
            M = cv2.getRotationMatrix2D((sw / 2.0, sh / 2.0), angle, 1.0)
            roi_aligned = cv2.warpAffine(roi_sq, M, (sw, sh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        else:
            roi_aligned = roi_sq

        roi_512 = cv2.resize(cv2.cvtColor(roi_aligned, cv2.COLOR_BGR2RGB), (512, 512), interpolation=cv2.INTER_CUBIC)
        tensor = (roi_512.astype(np.float32) / 255.0 - 0.5) / 0.5
        tensor = np.transpose(tensor, (2, 0, 1))[None, ...]

        pred = session.run([out_name], {inp_name: tensor})[0]
        pred = np.transpose(pred[0], (1, 2, 0))
        pred = np.clip((pred + 1.0) * 0.5, 0.0, 1.0)
        pred_bgr = cv2.cvtColor((pred * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2BGR)
        pred_sq = cv2.resize(pred_bgr, (sw, sh), interpolation=cv2.INTER_LANCZOS4)

        if abs(angle) > 1.2:
            M_inv = cv2.getRotationMatrix2D((sw / 2.0, sh / 2.0), -angle, 1.0)
            pred_sq = cv2.warpAffine(pred_sq, M_inv, (sw, sh), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)

        pred_roi = pred_sq[pt: sh - pb if pb else sh, pl: sw - pr if pr else sw]
        if pred_roi.shape[:2] != roi.shape[:2]:
            pred_roi = cv2.resize(pred_roi, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_LANCZOS4)

        roi_lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)
        pred_lab = cv2.cvtColor(pred_roi, cv2.COLOR_BGR2LAB).astype(np.float32)
        l_diff = float(np.mean(roi_lab[:, :, 0]) - np.mean(pred_lab[:, :, 0]))
        pred_lab[:, :, 0] = np.clip(pred_lab[:, :, 0] + 0.55 * l_diff, 0, 255)
        pred_roi = cv2.cvtColor(pred_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

        mask = np.zeros(roi.shape[:2], dtype=np.float32)
        cv2.ellipse(
            mask,
            (roi.shape[1] // 2, roi.shape[0] // 2),
            (max(1, int(roi.shape[1] * 0.44)), max(1, int(roi.shape[0] * 0.47))),
            0,
            0,
            360,
            blend_cap,
            -1,
        )
        k = max(5, (int(0.18 * max(roi.shape[:2])) | 1))
        mask = cv2.GaussianBlur(mask, (k, k), 0)[:, :, None]

        blended = roi.astype(np.float32) * (1.0 - mask) + pred_roi.astype(np.float32) * mask
        out_img[cy0:cy1, cx0:cx1] = np.clip(blended, 0, 255).astype(np.uint8)
        restored_count += 1

    del session
    gc.collect()
    return out_img, restored_count


def ml_upscale_detailed(
    bgr,
    scale=4.0,
    model_name=None,
    face_restore=False,
    face_strength=0.72,
    deblur=False,
    progress=None,
    cancel_check=None,
):
    if not isinstance(bgr, np.ndarray) or bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.size == 0:
        raise ValueError("Expected a valid BGR image.")

    t0 = time.time()
    t_deblur = 0.0
    t_gfpgan = 0.0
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
            try:
                td0 = time.time()
                def _deb_prog(frac, d, tot):
                    if progress is not None:
                        progress(0.45 * frac, d, tot)
                work = ai_deblur(
                    work,
                    strength=0.92,
                    progress=_deb_prog if progress else None,
                    cancel_check=cancel_check,
                )
                t_deblur = time.time() - td0
                deblur_used = True
            except InterruptedError:
                raise
            except Exception as deb_exc:
                deblur_note = f"NAFNet deblur skipped ({deb_exc}); Real-ESRGAN and GFPGAN continued."
        else:
            deblur_note = (
                f"Optional NAFNet deblur model ({DEBLUR_MODEL['file']}) not found in models/; "
                "proceeding with Real-ESRGAN super-resolution."
            )

    def _esr_prog(frac, d, tot):
        if progress is not None:
            base_f = 0.45 if deblur_used else 0.0
            span_f = 0.45 if deblur_used else 0.85
            progress(base_f + span_f * frac, d, tot)

    te0 = time.time()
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
        progress=_esr_prog if progress else None,
        cancel_check=cancel_check,
    )
    t_esrgan = time.time() - te0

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
            tg0 = time.time()
            out, faces_restored = _restore_faces_gfpgan(out, blend_strength=face_strength)
            t_gfpgan = time.time() - tg0
        else:
            gfpgan_note = (
                f"Optional GFPGAN model ({GFPGAN_MODEL['file']}) is not installed in models/; "
                "Real-ESRGAN completed without GFPGAN."
            )

    if progress is not None:
        progress(1.0, 1, 1)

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
        "t_deblur": t_deblur,
        "t_esrgan": t_esrgan,
        "t_gfpgan": t_gfpgan,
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