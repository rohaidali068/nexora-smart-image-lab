
"""
NEXORA Smart Image Lab
Real-ESRGAN x4plus ONNX restoration engine.

Compatible with the existing app.py interface:
    ml_available()
    ml_upscale(bgr, scale, model_name)

Uses CPU inference with small overlapping tiles
to reduce memory usage on laptops.
"""

import cv2
import numpy as np
import urllib.request
from pathlib import Path

import onnxruntime as ort
import config


# --------------------------------------------------
# MODEL CONFIGURATION
# --------------------------------------------------

MODEL_NAME = "RealESRGAN_x4plus.onnx"

MODEL_URL = (
    "https://huggingface.co/anakhiu/realesrgan-onnx/"
    "resolve/main/realesrgan_x4plus.onnx"
)

MODEL_SCALE = 4

# Small tiles are safer for an 8 GB RAM laptop.
TILE_SIZE = 128
TILE_PADDING = 16

MODELS = {
    "Balanced (LapSRN)": {
        "name": MODEL_NAME,
        "max_side": 2048
    },
    "Fast (FSRCNN)": {
        "name": MODEL_NAME,
        "max_side": 2048
    },
    "Best quality (EDSR, slowest)": {
        "name": MODEL_NAME,
        "max_side": 2048
    }
}

DEFAULT_MODEL = "Balanced (LapSRN)"

_SESSION = None


# --------------------------------------------------
# AVAILABILITY
# --------------------------------------------------

def ml_available():
    """Check whether ONNX Runtime is installed."""

    try:
        return "CPUExecutionProvider" in ort.get_available_providers()
    except Exception:
        return False


# --------------------------------------------------
# MODEL DOWNLOAD
# --------------------------------------------------

def _model_path():
    return Path(config.MODELS_DIR) / MODEL_NAME


def _download_model():

    config.MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    destination = _model_path()

    # Real-ESRGAN ONNX model is approximately 67 MB.
    if destination.exists() and destination.stat().st_size > 50_000_000:
        return destination

    temporary = destination.with_suffix(".download")

    request = urllib.request.Request(
        MODEL_URL,
        headers={"User-Agent": "Mozilla/5.0"}
    )

    try:
        print("NEXORA: Downloading Real-ESRGAN x4plus...")

        with urllib.request.urlopen(request, timeout=300) as response:
            with open(temporary, "wb") as file:
                while True:
                    chunk = response.read(1024 * 1024)

                    if not chunk:
                        break

                    file.write(chunk)

        if temporary.stat().st_size < 50_000_000:
            raise RuntimeError(
                "Downloaded model is incomplete or invalid."
            )

        temporary.replace(destination)

        print("NEXORA: Real-ESRGAN model downloaded.")

        return destination

    except Exception as error:

        if temporary.exists():
            temporary.unlink()

        raise RuntimeError(
            f"Could not download Real-ESRGAN model: {error}"
        ) from error


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

def _load_model():

    global _SESSION

    if _SESSION is None:

        if not ml_available():
            raise RuntimeError(
                "ONNX Runtime is not installed."
            )

        path = _download_model()

        options = ort.SessionOptions()

        # Limit CPU threads to reduce laptop memory/CPU pressure.
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )

        try:
            _SESSION = ort.InferenceSession(
                str(path),
                sess_options=options,
                providers=["CPUExecutionProvider"]
            )

        except Exception as error:
            raise RuntimeError(
                f"Real-ESRGAN model loading failed: {error}"
            ) from error

        print("NEXORA: Real-ESRGAN AI engine loaded.")

    return _SESSION


# --------------------------------------------------
# RUN ONE AI TILE
# --------------------------------------------------

def _run_tile(session, bgr_tile):

    # OpenCV BGR -> RGB
    rgb = cv2.cvtColor(
        bgr_tile,
        cv2.COLOR_BGR2RGB
    )

    # Model expects RGB float32 in range 0..1.
    image = rgb.astype(np.float32) / 255.0

    # HWC -> NCHW
    tensor = np.transpose(
        image,
        (2, 0, 1)
    )[None, ...]

    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    result = session.run(
        [output_name],
        {input_name: tensor}
    )[0]

    if result.ndim != 4 or result.shape[0] != 1:
        raise RuntimeError(
            f"Unexpected model output: {result.shape}"
        )

    # NCHW -> HWC
    result = result[0].transpose(1, 2, 0)

    result = np.nan_to_num(
        result,
        nan=0.0,
        posinf=1.0,
        neginf=0.0
    )

    result = np.clip(result, 0.0, 1.0)

    result = (
        result * 255.0
    ).round().astype(np.uint8)

    # RGB -> BGR
    return cv2.cvtColor(
        result,
        cv2.COLOR_RGB2BGR
    )


# --------------------------------------------------
# MEMORY-FRIENDLY TILED INFERENCE
# --------------------------------------------------

def _run_tiled(session, bgr):

    height, width = bgr.shape[:2]

    output = np.zeros(
        (
            height * MODEL_SCALE,
            width * MODEL_SCALE,
            3
        ),
        dtype=np.uint8
    )

    for y in range(0, height, TILE_SIZE):

        for x in range(0, width, TILE_SIZE):

            # Core tile.
            y_end = min(y + TILE_SIZE, height)
            x_end = min(x + TILE_SIZE, width)

            # Add surrounding pixels to reduce tile edges.
            y0 = max(0, y - TILE_PADDING)
            x0 = max(0, x - TILE_PADDING)

            y1 = min(
                height,
                y_end + TILE_PADDING
            )

            x1 = min(
                width,
                x_end + TILE_PADDING
            )

            tile = np.ascontiguousarray(
                bgr[y0:y1, x0:x1]
            )

            enhanced = _run_tile(
                session,
                tile
            )

            # Crop away the padding.
            crop_y = (y - y0) * MODEL_SCALE
            crop_x = (x - x0) * MODEL_SCALE

            crop_h = (y_end - y) * MODEL_SCALE
            crop_w = (x_end - x) * MODEL_SCALE

            central = enhanced[
                crop_y:crop_y + crop_h,
                crop_x:crop_x + crop_w
            ]

            output[
                y * MODEL_SCALE:y * MODEL_SCALE + crop_h,
                x * MODEL_SCALE:x * MODEL_SCALE + crop_w
            ] = central

    return output


# --------------------------------------------------
# MAIN NEXORA AI FUNCTION
# --------------------------------------------------

def ml_upscale(bgr, scale, model_name=DEFAULT_MODEL):
    """
    Real-ESRGAN x4plus image restoration.

    Input: BGR image
    Output: Enhanced BGR image

    Supports requested output scales by resizing
    the AI-enhanced 4x result.
    """

    if not ml_available():
        raise RuntimeError(
            "ONNX Runtime is unavailable."
        )

    if bgr is None or not isinstance(bgr, np.ndarray):
        raise ValueError("Invalid image.")

    if bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.size == 0:
        raise ValueError("Expected a valid BGR image.")

    scale = float(scale)

    if scale <= 0:
        raise ValueError("Scale must be greater than zero.")

    height, width = bgr.shape[:2]

    target_width = max(
        1, int(round(width * scale))
    )

    target_height = max(
        1, int(round(height * scale))
    )

    session = _load_model()

    # Actual AI restoration at 4x.
    restored = _run_tiled(
        session,
        bgr
    )

    # Resize only when requested scale differs from 4x.
    if (
        restored.shape[1] != target_width
        or restored.shape[0] != target_height
    ):

        interpolation = (
            cv2.INTER_AREA
            if scale < MODEL_SCALE
            else cv2.INTER_LANCZOS4
        )

        restored = cv2.resize(
            restored,
            (target_width, target_height),
            interpolation=interpolation
        )

    return np.ascontiguousarray(restored)
