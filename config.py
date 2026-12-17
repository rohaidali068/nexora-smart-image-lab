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
ULTRA_CLARITY_MODE = "Ultra Clarity"
PROFESSIONAL_MODE = "Professional AI"

# Exactly two modes are shown in the main Enhance interface.
MAIN_MODES = {
    SMART_MODE: "Remini-style adaptive enhancement: fast AI detail recovery for blurry, low-resolution or compressed photos; clean images use the quick CPU pipeline. Processing time depends on image size and laptop CPU.",
    ULTRA_CLARITY_MODE: "Multi-stage restoration: optional NAFNet AI deblurring for very soft images, Real-ESRGAN AI super-resolution, then natural detail and colour finishing. Laptop model is the default; higher quality is optional when RAM allows.",
    PROFESSIONAL_MODE: "Laptop-optimized AI upscaling with natural face protection; NAFNet is reserved for severe blur. Target: around 90 seconds on supported laptop-sized images; actual time depends on image size and CPU.",
}

# Retain legacy mode descriptions for internal compatibility and existing tests.
MODES = {
    **MAIN_MODES,
    "Fast Enhancement": "Quick crispness, lighting balance, and natural color clarity on CPU.",
    "HD Enhancement": "Balanced multi-stage restoration, edge clarity, and clean 2x/HD detail.",
    "Ultra HD Enhancement": "Deep texture recovery with Real-ESRGAN AI super-resolution and micro-detail.",
    "Professional AI Restoration": "Full AI pipeline: NAFNet deblurring (when available) + Real-ESRGAN + polish.",
    "Portrait Enhancement": "Improves portrait clarity with optional face retouching OFF by default; AI upscaling may still alter fine details.",
    "Old Photo Restoration": "Reduces scratches, noise, fading, and color casts in aged photographs.",
}

# ----------------------------------------------------------------------
# Storage & Session persistence
# ----------------------------------------------------------------------
RETENTION_HOURS = 48         # images are deleted automatically after this time
REMEMBER_ME_DAYS = 30        # persistent cookie session lifetime when Remember Me is enabled