
"""
NEXORA Smart Image Lab - ml_engine.py

Real-ESRGAN AI image upscaling using ONNX Runtime.
Designed for CPU processing and laptops with limited RAM.

Install:
    python -m pip install onnxruntime

The AI model downloads automatically on first use.

Used by app.py:
    ml_available()
    ai_status(model_name)
    ml_upscale(bgr, scale, model_name)
"""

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

MODELS = {
    "Fast (recommended for laptops)": {
        "file": "realesr-general-x4v3.onnx",
        "urls": [
            HF + "relax123666/clearpic-models/resolve/main/realesr-general-x4v3.onnx"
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
        "max_side": 512,
        "tile": 96,
        "pad": 12,
    },
}

DEFAULT_MODEL = "Fast (recommended for laptops)"

SCALE = 4
AI_BLEND = 0.30

INSTALL_HINT = (
    "ONNX Runtime is not installed. Run: "
    "python -m pip install onnxruntime"
)

_lock = threading.RLock()
_download_lock = threading.RLock()
_sessions = {}


def _info(model_name=None):
    """Return selected model settings."""
    return MODELS.get(model_name, MODELS[DEFAULT_MODEL])


def _model_path(model_name=None):
    """Return the model's local path."""
    return config.MODELS_DIR / _info(model_name)["file"]


# ---------------------------------------------------------
# AI AVAILABILITY
# ---------------------------------------------------------

def ml_available():
    """Check whether ONNX Runtime supports CPU execution."""
    try:
        return (
            ort is not None
            and "CPUExecutionProvider" in ort.get_available_providers()
        )
    except Exception:
        return False


def model_ready(model_name=None):
    """Check whether the selected model file exists and is large enough."""
    info = _info(model_name)
    path = _model_path(model_name)

    try:
        return (
            path.exists()
            and path.stat().st_size >= info["min_mb"] * 1024 * 1024
        )
    except OSError:
        return False


def ai_status(model_name=None):
    """Return AI information for the Streamlit sidebar."""
    available = ml_available()
    ready = model_ready(model_name)

    note = None
    error = None

    if not available:
        error = INSTALL_HINT

    elif not ready:
        note = (
            f"The AI model (about {_info(model_name)['size_mb']} MB) "
            "will download automatically when you first use AI enhancement."
        )

    providers = []

    if ort is not None:
        try:
            providers = ort.get_available_providers()
        except Exception:
            providers = []

    return {
        "available": available,
        "ready": ready,
        "error": error,
        "note": note,
        "model": _info(model_name)["file"],
        "model_path": str(_model_path(model_name)),
        "providers": providers,
    }


# ---------------------------------------------------------
# MODEL DOWNLOAD
# ---------------------------------------------------------

def download_model(model_name=None, progress=None):
    """
    Download the selected model once.
    progress receives a number from 0.0 to 1.0.
    """
    info = _info(model_name)
    dest = _model_path(model_name)

    with _download_lock:

        if model_ready(model_name):
            return dest

        config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

        tmp = dest.with_suffix(".download")
        min_bytes = int(info["min_mb"] * 1024 * 1024)

        last_error = None

        for url in info["urls"]:

            try:
                request = urllib.request.Request(
                    url,
                    headers={
                        "User-Agent": "NEXORA-Smart-Image-Lab"
                    },
                )

                with urllib.request.urlopen(
                    request,
                    timeout=90
                ) as response:

                    total = int(
                        response.headers.get("Content-Length") or 0
                    )

                    done = 0

                    with open(tmp, "wb") as file:

                        while True:
                            chunk = response.read(256 * 1024)

                            if not chunk:
                                break

                            file.write(chunk)
                            done += len(chunk)

                            if progress and total:
                                progress(
                                    min(1.0, done / total)
                                )

                if not tmp.exists():
                    raise RuntimeError("Model download failed.")

                if tmp.stat().st_size < min_bytes:
                    raise RuntimeError(
                        "Downloaded file is too small to be a valid model."
                    )

                with open(tmp, "rb") as file:
                    header = file.read(512).lower()

                if b"<html" in header or b"<!doctype html" in header:
                    raise RuntimeError(
                        "The download returned a web page, not an ONNX model."
                    )

                os.replace(tmp, dest)

                if progress:
                    progress(1.0)

                return dest

            except Exception as error:

                last_error = error

                try:
                    if tmp.exists():
                        tmp.unlink()
                except OSError:
                    pass

        raise RuntimeError(
            f"Could not download the AI model: {last_error}\n"
            f"Check your internet connection. Model URL: {info['urls'][0]}"
        )


# ---------------------------------------------------------
# LOAD ONNX MODEL
# ---------------------------------------------------------

def _get_session(model_name=None):
    """Load and cache the ONNX model session."""

    if not ml_available():
        raise RuntimeError(INSTALL_HINT)

    path = download_model(model_name)
    key = str(path.resolve())

    with _lock:

        if key not in _sessions:

            options = ort.SessionOptions()

            options.intra_op_num_threads = max(
                1,
                min(4, os.cpu_count() or 2)
            )

            options.inter_op_num_threads = 1

            options.graph_optimization_level = (
                ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            )

            session = ort.InferenceSession(
                key,
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )

            if not session.get_inputs() or not session.get_outputs():
                raise RuntimeError(
                    "The ONNX model does not contain valid input/output layers."
                )

            _sessions[key] = session

        return _sessions[key]


# ---------------------------------------------------------
# RUN ONE AI TILE
# ---------------------------------------------------------

def _run_tile(session, tile_bgr):
    """Process one image tile through Real-ESRGAN."""

    if tile_bgr is None or tile_bgr.size == 0:
        raise ValueError("Empty image tile.")

    rgb = cv2.cvtColor(
        tile_bgr,
        cv2.COLOR_BGR2RGB
    )

    input_tensor = (
        np.transpose(
            rgb.astype(np.float32) / 255.0,
            (2, 0, 1)
        )[None, ...]
    )

    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    output = session.run(
        [output_name],
        {input_name: input_tensor}
    )[0]

    if output.ndim != 4:
        raise RuntimeError(
            "Unexpected AI model output shape: "
            f"{output.shape}"
        )

    # Standard Real-ESRGAN ONNX output is NCHW.
    output = output[0].transpose(1, 2, 0)

    output = np.nan_to_num(
        output,
        nan=0.0,
        posinf=1.0,
        neginf=0.0
    )

    output = (
        np.clip(output, 0.0, 1.0) * 255.0
    ).round().astype(np.uint8)

    return cv2.cvtColor(
        output,
        cv2.COLOR_RGB2BGR
    )


# ---------------------------------------------------------
# TILE PROCESSING
# ---------------------------------------------------------

def _run_tiled(session, img, tile, pad):
    """Process an image in small overlapping tiles."""

    height, width = img.shape[:2]

    output_scale = SCALE

    output = np.zeros(
        (
            height * output_scale,
            width * output_scale,
            3
        ),
        dtype=np.uint8
    )

    for y in range(0, height, tile):

        for x in range(0, width, tile):

            y0 = max(0, y - pad)
            x0 = max(0, x - pad)

            y1 = min(height, y + tile + pad)
            x1 = min(width, x + tile + pad)

            piece = np.ascontiguousarray(
                img[y0:y1, x0:x1]
            )

            upscaled = _run_tile(
                session,
                piece
            )

            crop_y = (y - y0) * output_scale
            crop_x = (x - x0) * output_scale

            tile_height = min(
                tile,
                height - y
            ) * output_scale

            tile_width = min(
                tile,
                width - x
            ) * output_scale

            output[
                y * output_scale:y * output_scale + tile_height,
                x * output_scale:x * output_scale + tile_width
            ] = upscaled[
                crop_y:crop_y + tile_height,
                crop_x:crop_x + tile_width
            ]

    return output


# ---------------------------------------------------------
# MAIN AI UPSCALING FUNCTION
# ---------------------------------------------------------

def ml_upscale(bgr, scale=4.0, model_name=None):
    """
    AI upscale a BGR image using Real-ESRGAN.

    The result is blended with a resized copy of the original
    to reduce artificial details and preserve a natural look.
    """

    if (
        not isinstance(bgr, np.ndarray)
        or bgr.ndim != 3
        or bgr.shape[2] != 3
        or bgr.size == 0
    ):
        raise ValueError("Expected a valid BGR image.")

    if bgr.dtype != np.uint8:
        bgr = np.clip(
            bgr,
            0,
            255
        ).astype(np.uint8)

    scale = float(scale)

    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Scale must be a positive number.")

    if scale <= 1.001:
        return bgr.copy()

    info = _info(model_name)

    height, width = bgr.shape[:2]

    target_width = max(
        1,
        int(round(width * scale))
    )

    target_height = max(
        1,
        int(round(height * scale))
    )

    target = (
        target_width,
        target_height
    )

    # Load the AI model.
    session = _get_session(model_name)

    original = np.ascontiguousarray(bgr.copy())

    # Reduce large input images to protect laptop memory.
    source = original

    longest_side = max(height, width)

    if longest_side > info["max_side"]:

        ratio = info["max_side"] / float(longest_side)

        new_width = max(
            1,
            int(round(width * ratio))
        )

        new_height = max(
            1,
            int(round(height * ratio))
        )

        source = cv2.resize(
            original,
            (new_width, new_height),
            interpolation=cv2.INTER_AREA
        )

    # Run Real-ESRGAN in tiles.
    restored = _run_tiled(
        session,
        source,
        info["tile"],
        info["pad"]
    )

    # Resize AI output to the requested dimensions.
    interpolation = (
        cv2.INTER_AREA
        if restored.shape[1] >= target_width
        and restored.shape[0] >= target_height
        else cv2.INTER_LANCZOS4
    )

    ai = cv2.resize(
        restored,
        target,
        interpolation=interpolation
    )

    # Resize original image as a natural-detail reference.
    base = cv2.resize(
        original,
        target,
        interpolation=cv2.INTER_LANCZOS4
    )

    # Conservative blending helps reduce artificial patterns.
    result = cv2.addWeighted(
        ai,
        AI_BLEND,
        base,
        1.0 - AI_BLEND,
        0
    )

    return np.ascontiguousarray(
        np.clip(result, 0, 255).astype(np.uint8)
    )


# ---------------------------------------------------------
# OPTIONAL: DOWNLOAD MODEL BEFORE STARTING THE APP
# ---------------------------------------------------------

if __name__ == "__main__":

    print("NEXORA AI Model Setup")
    print("---------------------")

    if not ml_available():
        print(INSTALL_HINT)

    else:
        print("ONNX Runtime is available.")
        print("Downloading the recommended AI model...")

        try:
            path = download_model(
                DEFAULT_MODEL,
                progress=lambda value: print(
                    f"Download: {value * 100:.1f}%"
                )
            )

            print("\nAI model downloaded successfully.")
            print("Saved at:", path)

        except Exception as error:
            print("\nDownload failed:")
            print(error)
