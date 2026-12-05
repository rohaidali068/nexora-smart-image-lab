
"""
NEXORA Smart Image Lab - config.py

Central settings used by all project files.
"""

from pathlib import Path


# ---------------------------------------------------------
# APP INFORMATION
# ---------------------------------------------------------

APP_NAME = "NEXORA Smart Image Lab"

APP_TAGLINE = (
    "Turn blurry, old and low-quality photos "
    "into sharp, clear, 4K-ready images."
)


# ---------------------------------------------------------
# PROJECT DIRECTORIES
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
ASSETS_DIR = BASE_DIR / "assets"
MODELS_DIR = BASE_DIR / "models"

DB_PATH = BASE_DIR / "nexora.db"


# ---------------------------------------------------------
# UPLOAD SETTINGS
# ---------------------------------------------------------

ALLOWED_TYPES = [
    "jpg",
    "jpeg",
    "png",
    "webp",
]

MAX_UPLOAD_MB = 20

MAX_INPUT_SIDE = 1280


# ---------------------------------------------------------
# OUTPUT SETTINGS
# ---------------------------------------------------------

# Maximum longest-side output dimension.
MAX_OUTPUT_SIDE = 3840

# 4K Ultra HD longest-side dimension.
UHD_SIDE = 3840

SIZE_OPTIONS = [
    "Original size",
    "2x bigger",
    "4x bigger",
    "4K Ultra HD",
]


# ---------------------------------------------------------
# ENHANCEMENT MODES
# ---------------------------------------------------------

SMART_MODE = "Smart Auto (recommended)"

MODES = {
    SMART_MODE:
        "NEXORA analyzes your photo and picks the best fixes automatically.",

    "Auto Enhance":
        "Balanced improvement for most photos.",

    "Sharpen (Blurry photo)":
        "Brings back detail and edges in blurry photos.",

    "Denoise (Noisy photo)":
        "Removes grain and noise, good for night or low-light photos.",

    "Old Photo Restore":
        "Fixes fading, scratches and low contrast in old photos.",

    "Portrait Boost":
        "Gently improves portrait details while preserving natural appearance.",

    "Colorful Pop":
        "Makes colors richer and more vivid.",
}


# ---------------------------------------------------------
# HISTORY AND STORAGE
# ---------------------------------------------------------

RETENTION_HOURS = 48


# ---------------------------------------------------------
# CREATE REQUIRED FOLDERS
# ---------------------------------------------------------

for folder in (
    UPLOAD_DIR,
    OUTPUT_DIR,
    ASSETS_DIR,
    MODELS_DIR,
):
    folder.mkdir(
        parents=True,
        exist_ok=True
    )
