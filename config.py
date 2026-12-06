"""
NEXORA Smart Image Lab - config.py
Central settings used by all other files.
"""
from pathlib import Path

# ----------------------------------------------------------------------
# App info
# ----------------------------------------------------------------------
APP_NAME = "NEXORA Smart Image Lab"
APP_TAGLINE = "Turn blurry, old and low-quality photos into sharp, clear, 4K-ready images."

# ----------------------------------------------------------------------
# Folders (always relative to this file, so it works from any location)
# ----------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
ASSETS_DIR = BASE_DIR / "assets"
MODELS_DIR = BASE_DIR / "models"      # AI model files are downloaded/placed here
DB_PATH = BASE_DIR / "nexora.db"

# ----------------------------------------------------------------------
# Upload / output limits
# ----------------------------------------------------------------------
ALLOWED_TYPES = ["jpg", "jpeg", "png", "webp"]
MAX_UPLOAD_MB = 20
MAX_INPUT_SIDE = 1280       # uploaded photos are shrunk to this (longest side)
MAX_OUTPUT_SIDE = 3840      # allows true 4K output while bounding memory safely
UHD_SIDE = 3840             # "4K Ultra HD" = 3840 pixels on the longest side

# ----------------------------------------------------------------------
# Output size choices (shown in the sidebar & Pro Studio AI Ultra Restore)
# ----------------------------------------------------------------------
SIZE_OPTIONS = ["Original size", "2x bigger", "4x bigger", "4K Ultra HD"]

STUDIO_AI_SCALES = [
    "Original resolution restoration",
    "2x AI Upscale",
    "4x AI Upscale",
    "4K Ultra HD",
]

# ----------------------------------------------------------------------
# Enhancement modes. The names here must match enhancement_engine.py
# ----------------------------------------------------------------------
SMART_MODE = "Smart Auto (recommended)"

MODES = {
    SMART_MODE: "NEXORA analyzes your photo and picks the best fixes automatically.",
    "Auto Enhance": "Balanced improvement for most photos.",
    "Sharpen (Blurry photo)": "Brings back detail and edges in blurry photos.",
    "Denoise (Noisy photo)": "Removes grain and noise, good for night or low-light photos.",
    "Old Photo Restore": "Fixes fading, scratches and low contrast in old photos.",
    "Portrait Boost": "Smooths skin lightly and sharpens eyes and details of faces.",
    "Colorful Pop": "Makes colors richer and more vivid.",
}

# ----------------------------------------------------------------------
# Storage
# ----------------------------------------------------------------------
RETENTION_HOURS = 48         # images are deleted automatically after this time