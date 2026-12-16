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
MAX_INPUT_SIDE = 1280       # bounded working-image limit for analysis and non-AI processing
PREVIEW_MAX_SIDE = 720      # lightweight image used for the main UI preview
PROCESSING_MAX_SIDE = MAX_INPUT_SIDE  # AI restoration separately uses the original with adaptive tiles
MAX_OUTPUT_SIDE = 3840      # allows true 4K export while bounding RAM safely
UHD_SIDE = 3840             # "4K Export" = 3840 pixels on the longest side

# ----------------------------------------------------------------------
# Output resolution choices
# ----------------------------------------------------------------------
SIZE_OPTIONS = [
    "Original Resolution",
    "2x Upscaling",
    "4x Upscaling",
    "4K Export",
]

STUDIO_AI_SCALES = [
    "Original Resolution",
    "2x Upscaling",
    "4x Upscaling",
    "4K Export",
]

# ----------------------------------------------------------------------
# Enhancement modes (preserved + new Remini/Wink-inspired modes)
# ----------------------------------------------------------------------
SMART_MODE = "Smart Enhancement"
PROFESSIONAL_MODE = "Professional AI"

# Keep exactly two primary enhancement modes in the main interface.
# Legacy processing functions remain in the codebase for compatibility with
# saved history and Pro Studio internals, but are not offered as main modes.
MODES = {
    SMART_MODE: "Fast automatic correction for lighting, colour, noise and mild softness. Target: about 8 seconds.",
    PROFESSIONAL_MODE: "Advanced AI restoration: NAFNet deblurring when blur is detected, followed by Real-ESRGAN super-resolution and natural finishing. Target: about 5 minutes depending on image size and CPU.",
}

# ----------------------------------------------------------------------
# Storage & Session persistence
# ----------------------------------------------------------------------
RETENTION_HOURS = 48         # images are deleted automatically after this time
REMEMBER_ME_DAYS = 30        # persistent cookie session lifetime when Remember Me is enabled