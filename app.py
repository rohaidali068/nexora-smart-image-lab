"""
NEXORA Smart Image Lab - app.py
Two-Stage AI Photo Enhancement (Stage 1: Deblur/Real-ESRGAN; Stage 2: YuNet + GFPGAN/CodeFormer)
& Pro Studio Platform.
Run locally with:  python -m streamlit run app.py
"""
import base64
import gc
import hashlib
import io
import json
import os
import time
import uuid
from datetime import datetime
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

import auth
import config
import database
import edit_studio
import theme
from enhancement_engine import analyze_image, compare_image_quality, enhance_image, smart_ai_needed, ultra_should_deblur
from image_pipeline import (
    create_preview_image,
    create_processing_image,
    load_original_image,
)

try:
    from ml_engine import (
        DEFAULT_MODEL,
        FACE_MODELS,
        MODELS as AI_MODELS,
        ai_status,
        available_memory_mb,
        codeformer_ready,
        deblur_ready,
        download_codeformer_model,
        download_deblur_model,
        download_gfpgan_model,
        face_model_ready,
        gfpgan_ready,
        is_model_loaded,
        ml_available,
        ml_upscale_detailed,
        preload_check,
    )
    AI_IMPORT_ERROR = None
except Exception as e:
    AI_IMPORT_ERROR = str(e)
    AI_MODELS = {"Fast (recommended for laptops)": {}}
    FACE_MODELS = ["GFPGAN v1.4", "CodeFormer (Identity Fidelity)"]
    DEFAULT_MODEL = "Fast (recommended for laptops)"

    def ml_available():
        return False

    def available_memory_mb():
        return None

    def deblur_ready():
        return False

    def gfpgan_ready():
        return False

    def codeformer_ready():
        return False

    def face_model_ready(face_model="GFPGAN v1.4"):
        return False

    def is_model_loaded(model_name=None):
        return False

    def preload_check(model_name=None):
        return False, f"AI Model: Not Available ({AI_IMPORT_ERROR})"

    def download_deblur_model(progress=None):
        raise RuntimeError(AI_IMPORT_ERROR)

    def download_gfpgan_model(progress=None):
        raise RuntimeError(AI_IMPORT_ERROR)

    def download_codeformer_model(progress=None):
        raise RuntimeError(AI_IMPORT_ERROR)

    def ml_upscale_detailed(bgr, scale, model_name=None, **kwargs):
        raise RuntimeError(f"AI module could not load: {AI_IMPORT_ERROR}")

    def ai_status(model_name=None):
        return {
            "available": False,
            "ready": False,
            "loaded": False,
            "model_state": "AI Model: Not Available",
            "restoration_state": "AI Restoration: Unavailable",
            "error": AI_IMPORT_ERROR,
            "device": "CPU",
            "gfpgan_ready": False,
            "codeformer_ready": False,
            "deblur_ready": False,
        }


def _font(size):
    for name in ("arialbd.ttf", "Arial Bold.ttf", "DejaVuSans-Bold.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            pass
    try:
        return ImageFont.load_default(size)
    except Exception:
        return ImageFont.load_default()


def make_logo():
    S = 512
    img = Image.new("RGB", (S, S), (6, 12, 34))
    d = ImageDraw.Draw(img)

    d.rounded_rectangle((14, 14, 498, 498), radius=90, fill=(56, 120, 255))
    d.rounded_rectangle((24, 24, 488, 488), radius=82, fill=(11, 20, 55))

    fx0, fy0, fx1, fy1 = 130, 80, 382, 300
    d.rounded_rectangle((fx0 - 8, fy0 - 8, fx1 + 8, fy1 + 8), radius=22, fill=(96, 165, 250))
    d.rectangle((fx0, fy0, fx1, fy1), fill=(0, 0, 0))
    mid = (fx0 + fx1) // 2

    d.rectangle((fx0, fy0, mid, fy1), fill=(150, 165, 185))
    d.polygon([(fx0, 230), (180, 160), (225, 205), (255, 175), (mid, 215), (mid, fy1), (fx0, fy1)], fill=(105, 118, 132))
    d.polygon([(fx0, 262), (mid, 250), (mid, fy1), (fx0, fy1)], fill=(88, 100, 112))

    d.rectangle((mid, fy0, fx1, fy1), fill=(40, 130, 235))
    d.polygon([(mid, 215), (300, 130), (345, 195), (365, 175), (fx1, 205), (fx1, fy1), (mid, fy1)], fill=(70, 120, 90))
    d.polygon([(285, 150), (300, 130), (318, 160), (302, 152)], fill=(245, 250, 255))
    d.polygon([(mid, 255), (fx1, 245), (fx1, fy1), (mid, fy1)], fill=(24, 110, 60))
    d.ellipse((330, 100, 372, 130), fill=(235, 245, 255))
    d.line((mid, fy0, mid, fy1), fill=(255, 255, 255), width=4)

    def star(cx, cy, r):
        k = r * 0.28
        d.polygon(
            [(cx, cy - r), (cx + k, cy - k), (cx + r, cy), (cx + k, cy + k),
             (cx, cy + r), (cx - k, cy + k), (cx - r, cy), (cx - k, cy - k)],
            fill=(255, 255, 255),
        )

    star(392, 70, 26)
    star(425, 120, 15)

    cx, cy, r = 372, 268, 46
    d.ellipse((cx - r - 5, cy - r - 5, cx + r + 5, cy + r + 5), fill=(80, 130, 255))
    d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(11, 20, 55))
    d.rounded_rectangle((cx - 26, cy - 26, cx + 26, cy + 26), radius=6, outline=(120, 190, 255), width=3)
    for off in (-14, 0, 14):
        d.line((cx + off, cy - 36, cx + off, cy - 26), fill=(120, 190, 255), width=3)
        d.line((cx + off, cy + 26, cx + off, cy + 36), fill=(120, 190, 255), width=3)
        d.line((cx - 36, cy + off, cx - 26, cy + off), fill=(120, 190, 255), width=3)
        d.line((cx + 26, cy + off, cx + 36, cy + off), fill=(120, 190, 255), width=3)

    f_ai = _font(30)
    bb = d.textbbox((0, 0), "AI", font=f_ai)
    d.text((cx - (bb[2] - bb[0]) / 2 - bb[0], cy - (bb[3] - bb[1]) / 2 - bb[1]), "AI", font=f_ai, fill=(255, 255, 255))
    d.arc((60, 150, 200, 330), start=110, end=250, fill=(80, 150, 255), width=8)

    f_title = _font(78)
    parts = [("NE", (255, 255, 255)), ("X", (70, 160, 255)), ("ORA", (255, 255, 255))]
    widths = [d.textlength(t, font=f_title) for t, _ in parts]
    x = (S - sum(widths)) / 2
    for (t, col), w in zip(parts, widths):
        d.text((x, 332), t, font=f_title, fill=col)
        x += w

    f_sub = _font(26)
    sub = "SMART IMAGE LAB"
    sw = d.textlength(sub, font=f_sub)
    sx = (S - sw) / 2
    d.text((sx, 432), sub, font=f_sub, fill=(200, 215, 240))
    d.line((60, 447, sx - 14, 447), fill=(80, 150, 255), width=3)
    d.line((sx + sw + 14, 447, S - 60, 447), fill=(80, 150, 255), width=3)
    return img


try:
    _own = config.ASSETS_DIR / "logo.jpg"
    logo_img = Image.open(_own).convert("RGB") if _own.exists() else make_logo()
except Exception:
    try:
        logo_img = make_logo()
    except Exception:
        logo_img = None


st.set_page_config(
    page_title=config.APP_NAME,
    page_icon=logo_img if logo_img is not None else "✨",
    layout="wide",
    initial_sidebar_state="auto",
)

APP_CSS = """
<style>
html, body, [data-testid="stAppViewContainer"] {
  max-width: 100% !important;
  overflow-x: hidden !important;
  font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif;
}
[data-testid="stAppViewContainer"] {
  background-color: #060b1e;
  background-image:
    radial-gradient(900px 480px at 8% -8%, rgba(37,99,235,.20), transparent 60%),
    radial-gradient(800px 460px at 100% 0%, rgba(124,58,237,.16), transparent 55%);
}
.block-container { padding-top: 1.8rem; max-width: 1280px; padding-left: 1.2rem; padding-right: 1.2rem; }
footer { visibility: hidden; }

.nx-user-box {
  padding: .75rem .95rem; margin-bottom: .6rem; border-radius: 14px;
  background: linear-gradient(135deg, rgba(37,99,235,.22), rgba(124,58,237,.18));
  border: 1px solid rgba(110,160,255,.42);
}
.nx-user-box b { display: block; color: #fff; font-size: .98rem; }
.nx-user-box small { color: #9db4de; font-size: .78rem; word-break: break-all; }

.nx-card {
  position: relative; border-radius: 18px; padding: 1.15rem 1.35rem; color: #e8eefc;
  border: 2px solid transparent; margin-bottom: 1rem;
  background: linear-gradient(#0b1330, #0b1330) padding-box,
              linear-gradient(120deg, #38bdf8, #6a8bff, #a78bfa, #38bdf8) border-box;
  background-size: 100% 100%, 300% 100%;
  animation: nxBorder 8s linear infinite;
  box-shadow: 0 10px 34px rgba(5,12,45,.45), 0 0 36px rgba(56,130,255,.10);
}
@keyframes nxBorder { to { background-position: 0 0, -300% 0; } }
.nx-card h3 { margin: 0 0 .45rem 0; color: #fff; font-size: 1.15rem; }

.nx-hero {
  display: flex; align-items: center; gap: 1.3rem; flex-wrap: wrap; padding: 1.3rem 1.5rem;
  background: linear-gradient(135deg, #0a1233, #152b73) padding-box,
              linear-gradient(120deg, #38bdf8, #6a8bff, #a78bfa, #38bdf8) border-box;
  background-size: 100% 100%, 300% 100%;
}
.nx-hero-logo { width: 96px; height: 96px; border-radius: 22px; box-shadow: 0 0 30px rgba(56,130,255,.65); }
.nx-hero h1 { margin: 0; font-size: clamp(1.5rem, 3.2vw, 2.25rem); color: #fff; line-height: 1.15; }
.nx-hero p { margin: .35rem 0 .65rem 0; color: #bcd0f5; font-size: clamp(.9rem, 1.5vw, 1.02rem); }
.nx-badges span {
  display: inline-block; margin: 0 7px 6px 0; padding: 3px 12px; border-radius: 999px;
  background: rgba(120,170,255,.16); border: 1px solid rgba(120,170,255,.4);
  color: #dbe7ff; font-size: .78rem; font-weight: 600;
}

.nx-top { display: flex; align-items: center; gap: 1rem; }
.nx-score { width: 88px; height: 88px; border-radius: 50%; display: flex; align-items: center; justify-content: center; flex: none; }
.nx-score-in {
  width: 70px; height: 70px; border-radius: 50%; background: #0b1330; display: flex; flex-direction: column;
  align-items: center; justify-content: center; line-height: 1;
}
.nx-score-in b { font-size: 1.6rem; color: #fff; }
.nx-score-in small { color: #8aa3d6; font-size: .68rem; margin-top: 2px; }
.nx-chip {
  display: inline-block; margin: 4px 6px 0 0; padding: 3px 11px; border-radius: 999px; font-size: .78rem;
  background: rgba(255,255,255,.06); border: 1px solid rgba(255,255,255,.14); color: #cfdcf7;
}
.nx-chip i { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 6px; background: #22c55e; }
.nx-chip.warn i { background: #f59e0b; }
.nx-chip.bad i { background: #ef4444; }
.nx-chip b { color: #fff; }
.nx-sug { list-style: none; margin: .8rem 0 0 0; padding: 0; }
.nx-sug li { display: flex; gap: 10px; align-items: flex-start; padding: 7px 0; border-top: 1px solid rgba(255,255,255,.08); }
.nx-ico { font-size: 1.2rem; width: 28px; text-align: center; flex: none; }
.nx-sug small { color: #9db4de; }

.nx-stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 1rem 0; }
.nx-stat {
  padding: .8rem 1rem; border-radius: 14px; color: #e8eefc; text-align: center;
  background: linear-gradient(145deg, #112050, #0b1433); border: 1px solid rgba(110,160,255,.4);
}
.nx-stat small { display: block; color: #8fa8dc; font-size: .73rem; letter-spacing: .06em; text-transform: uppercase; }
.nx-stat b { font-size: 1.15rem; color: #fff; }
.nx-row { display: flex; justify-content: space-between; align-items: center; padding: 7px 0; border-top: 1px solid rgba(255,255,255,.08); color: #cfdcf7; gap: 8px; flex-wrap: wrap; }
.nx-row:first-of-type { border-top: none; }
.nx-good { color: #4ade80; font-weight: 700; }
.nx-warn { color: #fbbf24; font-weight: 700; }
.nx-bad { color: #f87171; font-weight: 700; }

.nx-steps { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin: 1rem 0; }
.nx-step {
  padding: 1rem; border-radius: 16px; color: #e8eefc;
  background: linear-gradient(145deg, #112050, #0b1433);
  border: 1px solid rgba(110,160,255,.4);
}
.nx-step .n { font-size: 1.55rem; }
.nx-step b { color: #fff; }
.nx-step small { color: #9db4de; }

.nx-tech-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin: .8rem 0 1.2rem 0; }
.nx-tech {
  padding: .95rem 1.05rem; border-radius: 16px;
  background: linear-gradient(145deg, #101c46, #0a122e);
  border: 1px solid rgba(110,160,255,.38);
  transition: transform .2s ease, border-color .2s ease;
}
.nx-tech:hover { transform: translateY(-2px); border-color: #7dd3fc; }
.nx-tech b { display: block; color: #fff; font-size: 1rem; margin-bottom: .25rem; }
.nx-tech small { color: #9db4de; font-size: .84rem; line-height: 1.35; display: block; }

section[data-testid="stFileUploaderDropzone"], div[data-testid="stFileUploaderDropzone"] {
  border: 2px dashed #4f8cff; border-radius: 18px; background: rgba(56,130,255,.08); padding: 1.3rem;
  position: relative; z-index: 2; touch-action: manipulation;
}
section[data-testid="stFileUploaderDropzone"] button, div[data-testid="stFileUploaderDropzone"] button {
  min-height: 44px; touch-action: manipulation; cursor: pointer;
}
div[data-testid="stImage"] img {
  border-radius: 16px; border: 2px solid rgba(96,165,250,.55);
  box-shadow: 0 10px 30px rgba(0,0,0,.35), 0 0 24px rgba(56,130,255,.16);
}
div.stButton > button, div.stDownloadButton > button {
  border-radius: 12px; font-weight: 600; min-height: 42px; touch-action: manipulation;
  border: 1px solid rgba(110,160,255,.5); transition: all .18s ease;
}
div.stButton > button:hover, div.stDownloadButton > button:hover {
  transform: translateY(-1px); box-shadow: 0 6px 20px rgba(56,130,255,.38); border-color: #7db2ff;
}
div.stButton > button[kind="primary"], div.stDownloadButton > button[kind="primary"] {
  background: linear-gradient(135deg, #2563eb, #7c3aed); border: none; color: #fff;
  font-size: 1rem; box-shadow: 0 6px 22px rgba(56,130,255,.38);
}
button[data-baseweb="tab"] { font-weight: 600; font-size: 1rem; white-space: nowrap; }
div[data-baseweb="tab-list"] { overflow-x: auto; gap: 4px; scrollbar-width: none; }
div[data-baseweb="tab-highlight"] { background: linear-gradient(90deg, #38bdf8, #a78bfa); height: 3px; }
section[data-testid="stSidebar"] { border-right: 1px solid rgba(110,160,255,.3); }
div[data-testid="stExpander"] { border: 1px solid rgba(110,160,255,.35); border-radius: 14px; }
.hist-card {
  border: 1px solid rgba(110,160,255,.4); border-radius: 16px; padding: .85rem; margin-bottom: .9rem;
  background: rgba(11, 20, 51, .65);
}
.nx-workflow {
  display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px;
  margin: .35rem 0 1.1rem 0;
}
.nx-workflow-step {
  display: flex; align-items: flex-start; gap: .7rem; padding: .8rem .9rem;
  border: 1px solid rgba(110,160,255,.28); border-radius: 14px;
  background: linear-gradient(145deg, rgba(17,32,80,.86), rgba(11,20,51,.78));
}
.nx-workflow-step .n {
  display: grid; place-items: center; width: 28px; height: 28px; flex: none;
  border-radius: 9px; color: #dff4ff; font-weight: 800;
  background: rgba(56,189,248,.16); border: 1px solid rgba(56,189,248,.4);
}
.nx-workflow-step b { display: block; color: #fff; font-size: .9rem; }
.nx-workflow-step small { display: block; color: #9db4de; line-height: 1.4; margin-top: 2px; }
div[data-testid="stProgress"] > div > div > div {
  background: linear-gradient(90deg, #38bdf8, #6a8bff, #a78bfa);
}
@media (max-width: 720px) {
  .nx-workflow { grid-template-columns: 1fr; }
}

@media (max-width: 900px) {
  .block-container { padding-top: 1rem; padding-left: .75rem; padding-right: .75rem; }
  .nx-stats { grid-template-columns: repeat(2, 1fr); }
  .nx-steps, .nx-tech-grid { grid-template-columns: 1fr; }
  [data-testid="stHorizontalBlock"] { flex-direction: column !important; gap: .65rem !important; }
  [data-testid="column"] { width: 100% !important; flex: 1 1 100% !important; min-width: 100% !important; }
}
@media (max-width: 600px) {
  .nx-hero { padding: 1rem; gap: .85rem; }
  .nx-hero-logo { width: 68px; height: 68px; border-radius: 16px; }
  .nx-card { padding: .95rem 1rem; border-radius: 14px; }
  button[data-baseweb="tab"] { font-size: .9rem; padding-left: .55rem; padding-right: .55rem; }
  div.stButton > button, div.stDownloadButton > button { min-height: 44px; font-size: .95rem; }
}
</style>
"""
st.markdown(APP_CSS, unsafe_allow_html=True)

config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

if "initialized" not in st.session_state:
    database.init_db()
    database.cleanup_expired()
    st.session_state.initialized = True
    st.session_state.result = None
    st.session_state.source_key = None
    st.session_state.analysis = None
    st.session_state.proc_sig = None

# Cached, bounded derivatives of the current upload. These avoid repeating
# preview and processing resizes on every Streamlit rerun.
for _key in ("upload_preview", "upload_processing", "upload_derivatives_key"):
    st.session_state.setdefault(_key, None)

DEFAULTS = {
    "k_mode": config.SMART_MODE,
    "k_strength": 62,
    "k_ultra_strength": 0.75,
    "k_size": "2x Upscaling",
    "k_face": False,
    "k_face_light": 0,
    "k_hl": 50,
    "k_viv": 62,
    "k_clar": 68,
    "k_ai": True,
    "k_ai_model": DEFAULT_MODEL,
    "k_ultra_quality": "Laptop Optimized",
    "k_professional_quality": "Best Quality",
    "k_deblur": False,
    "k_gfpgan": False,
    "k_face_model": FACE_MODELS[0],
    "k_gfpgan_strength": 72,
    "k_codeformer_fidelity": 90,
}
for _k, _v in DEFAULTS.items():
    st.session_state.setdefault(_k, _v)

# One-time safety migration: old sessions may still hold face-retouch defaults.
if not st.session_state.get("_face_safety_defaults_v1"):
    st.session_state.k_face = False
    st.session_state.k_face_light = 0
    st.session_state.k_gfpgan = False
    st.session_state._face_safety_defaults_v1 = True

if st.session_state.k_mode not in config.MODES:
    st.session_state.k_mode = config.SMART_MODE
if st.session_state.k_size not in config.SIZE_OPTIONS:
    st.session_state.k_size = "2x Upscaling"
if st.session_state.k_ai_model not in AI_MODELS:
    st.session_state.k_ai_model = DEFAULT_MODEL
if st.session_state.k_face_model not in FACE_MODELS:
    st.session_state.k_face_model = FACE_MODELS[0]


def load_image(file) -> Image.Image:
    """Load and retain the EXIF-corrected original at its full uploaded resolution."""
    return load_original_image(file)


def image_to_buffer(img: Image.Image, fmt: str = "PNG") -> io.BytesIO:
    """Encode an image into a seekable buffer only when a download is requested."""
    buf = io.BytesIO()
    rgb = img if img.mode == "RGB" else img.convert("RGB")
    if fmt.upper() in ("JPG", "JPEG"):
        rgb.save(buf, "JPEG", quality=95, subsampling=0)
    else:
        rgb.save(buf, "PNG", compress_level=1)
    buf.seek(0)
    return buf


def image_download_factory(img: Image.Image, fmt: str):
    """Create Streamlit's zero-argument deferred download callback."""
    def make_download():
        return image_to_buffer(img, fmt)
    return make_download


def file_download_factory(path: Path):
    """Read a history image only when its download button is clicked."""
    def make_download():
        return path.read_bytes()
    return make_download


def to_data_uri(img: Image.Image, fmt: str = "JPEG", quality: int = 90) -> str:
    buf = io.BytesIO()
    rgb = img if img.mode == "RGB" else img.convert("RGB")
    if fmt.upper() == "PNG":
        rgb.save(buf, "PNG", compress_level=1)
        mime = "image/png"
    else:
        rgb.save(buf, "JPEG", quality=quality, subsampling=0)
        mime = "image/jpeg"
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def target_scale(size_label, w, h):
    if size_label in ("2x Upscaling", "2x bigger"):
        s = 2.0
    elif size_label in ("4x Upscaling", "4x bigger"):
        s = 4.0
    elif size_label in ("4K Export", "4K Ultra HD"):
        s = config.UHD_SIDE / float(max(w, h))
    else:
        s = 1.0
    max_side = max(1, int(max(w, h)))
    return max(1.0 / max_side, min(s, config.MAX_OUTPUT_SIDE / float(max_side)))


def save_result(name, before, after, mode, scale):
    """Persist both images and the history row as one recoverable operation."""
    rid = uuid.uuid4().hex
    original_path = config.UPLOAD_DIR / f"{rid}_original.jpg"
    enhanced_path = config.OUTPUT_DIR / f"{rid}_enhanced.jpg"
    original_tmp = config.UPLOAD_DIR / f".{rid}_original.tmp"
    enhanced_tmp = config.OUTPUT_DIR / f".{rid}_enhanced.tmp"

    try:
        before.save(original_tmp, format="JPEG", quality=90)
        after.save(enhanced_tmp, format="JPEG", quality=94, subsampling=0)
        os.replace(original_tmp, original_path)
        os.replace(enhanced_tmp, enhanced_path)
        return database.add_record(
            name,
            mode,
            int(round(scale)),
            str(original_path),
            str(enhanced_path),
            owner=auth.current_owner(),
            output_width=after.width,
            output_height=after.height,
        )
    except Exception:
        for path in (original_tmp, enhanced_tmp, original_path, enhanced_path):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        raise


@st.cache_data(show_spinner=False, max_entries=24)
def history_thumb(path_str, mtime):
    # Keep the thumbnail cache bounded: history can contain many high-resolution files.
    with Image.open(path_str) as source:
        try:
            source.draft("RGB", (520, 520))
        except Exception:
            pass
        im = source.convert("RGB")
        im.thumbnail((480, 480), Image.Resampling.LANCZOS)
        return im


def apply_recommended():
    info = st.session_state.get("analysis")
    if not info:
        return
    rec = info["recommended"]
    st.session_state.k_mode = rec["mode"] if rec["mode"] in config.MODES else config.SMART_MODE
    st.session_state.k_strength = rec["strength"]
    st.session_state.k_size = rec["size"] if rec["size"] in config.SIZE_OPTIONS else "2x Upscaling"
    # Recommendations must never silently enable face-altering operations.
    st.session_state.k_face = False
    st.session_state.k_face_light = 0
    st.session_state.k_hl = rec["highlights"]
    st.session_state.k_viv = rec["vividness"]
    st.session_state.k_clar = rec["clarity"]
    if ml_available() and rec.get("use_ai"):
        st.session_state.k_ai = True


# ----------------------------------------------------------------------
# Splash & Branded NEXORA Processing Overlay
# ----------------------------------------------------------------------
def build_splash_html(logo_uri):
    import random
    rnd = random.Random(7)
    dots = "".join(
        f'<i style="left:{rnd.randint(2, 98)}%;top:{rnd.randint(5, 95)}%;'
        f'width:{rnd.randint(3, 7)}px;height:{rnd.randint(3, 7)}px;'
        f'animation-delay:{rnd.uniform(0, 3):.2f}s;'
        f'animation-duration:{rnd.uniform(3, 6):.2f}s"></i>'
        for _ in range(24)
    )
    logo_tag = f'<img class="nx-logo" src="{logo_uri}">' if logo_uri else ""
    return f"""
<style>
#nx-splash {{
  position: fixed; inset: 0; z-index: 1000000;
  display: flex; flex-direction: column; align-items: center; justify-content: center;
  text-align: center; overflow: hidden; font-family: 'Segoe UI', Arial, sans-serif;
  background: radial-gradient(circle at 50% 38%, #14338a 0%, #0b1437 48%, #050a1f 100%);
  animation: nxFadeOut .85s ease 3.6s forwards;
}}
#nx-splash .nx-welcome {{ z-index: 2; margin-top: 18px; color: #9ec5ff; font-size: 1.05rem; font-weight: 700; letter-spacing: .5em; padding-left: .5em; }}
@keyframes nxFadeOut {{ to {{ opacity: 0; visibility: hidden; pointer-events: none; }} }}
#nx-splash .nx-orb {{ position: absolute; border-radius: 50%; filter: blur(70px); opacity: .55; }}
#nx-splash .nx-o1 {{ width: 420px; height: 420px; background: #2563eb; top: -120px; left: -100px; }}
#nx-splash .nx-o2 {{ width: 380px; height: 380px; background: #7c3aed; bottom: -140px; right: -90px; }}
#nx-splash .nx-dots i {{ position: absolute; border-radius: 50%; background: #9ec5ff; opacity: 0; animation: nxTwinkle 4s ease-in-out infinite; }}
@keyframes nxTwinkle {{ 0%,100% {{ opacity: 0; transform: translateY(0); }} 50% {{ opacity: .9; transform: translateY(-18px); }} }}
#nx-splash .nx-logo-wrap {{ position: relative; width: 190px; height: 190px; display: flex; align-items: center; justify-content: center; z-index: 2; }}
#nx-splash .nx-logo {{ width: 136px; height: 136px; border-radius: 30px; box-shadow: 0 0 40px rgba(56,130,255,.75); }}
#nx-splash .nx-ring {{ position: absolute; inset: 0; border-radius: 50%; border: 3px solid transparent; border-top-color: #38bdf8; border-right-color: #6a8bff; animation: nxSpin 2.2s linear infinite; }}
@keyframes nxSpin {{ to {{ transform: rotate(360deg); }} }}
#nx-splash .nx-title {{ z-index: 2; margin: 14px 0 0 0; font-weight: 800; font-size: clamp(2.4rem, 8vw, 4.8rem); color: #fff; letter-spacing: .12em; }}
#nx-splash .nx-sub {{ z-index: 2; margin-top: 8px; color: #cfe0ff; font-size: 1rem; font-weight: 600; letter-spacing: .34em; }}
#nx-splash .nx-bar {{ position: absolute; bottom: 9%; left: 50%; transform: translateX(-50%); z-index: 2; width: min(280px, 65vw); height: 5px; border-radius: 99px; background: rgba(255,255,255,.14); overflow: hidden; }}
#nx-splash .nx-bar span {{ display: block; height: 100%; width: 0; border-radius: 99px; background: linear-gradient(90deg, #38bdf8, #6a8bff, #a78bfa); animation: nxLoad 3.2s ease-in-out .2s forwards; }}
@keyframes nxLoad {{ to {{ width: 100%; }} }}
</style>
<div id="nx-splash">
  <div class="nx-orb nx-o1"></div><div class="nx-orb nx-o2"></div>
  <div class="nx-dots">{dots}</div>
  <div class="nx-logo-wrap"><div class="nx-ring"></div>{logo_tag}</div>
  <div class="nx-welcome">WELCOME TO</div>
  <div class="nx-title">NEXORA</div>
  <div class="nx-sub">SMART IMAGE LAB</div>
  <div class="nx-bar"><span></span></div>
</div>
"""


def show_splash():
    if st.session_state.get("splash_done"):
        return
    st.session_state.splash_done = True
    uri = ""
    if logo_img is not None:
        small = logo_img.copy()
        small.thumbnail((240, 240), Image.LANCZOS)
        uri = to_data_uri(small)
    st.markdown(build_splash_html(uri), unsafe_allow_html=True)


LOADING_TEMPLATE = """
<style>
#nx-load {
  position: fixed; inset: 0; z-index: 1000001; display: flex; align-items: center; justify-content: center;
  background: rgba(5,10,31,.90); backdrop-filter: blur(10px); -webkit-backdrop-filter: blur(10px);
  font-family: 'Segoe UI', Arial, sans-serif; animation: nxLIn .25s ease both;
}
@keyframes nxLIn { from { opacity: 0; } to { opacity: 1; } }
#nx-load .box {
  text-align: center; padding: 2rem 2.2rem 2.8rem 2.2rem; border-radius: 24px; max-width: 540px; width: 92%;
  border: 2px solid transparent;
  background: linear-gradient(145deg, #0f1c4d, #07102b) padding-box,
              linear-gradient(120deg, #38bdf8, #6a8bff, #a78bfa, #38bdf8) border-box;
  background-size: 100% 100%, 300% 100%; animation: nxLBorder 5s linear infinite;
  box-shadow: 0 0 70px rgba(56,130,255,.38);
}
@keyframes nxLBorder { to { background-position: 0 0, -300% 0; } }
#nx-load .brand { font-size: .85rem; letter-spacing: .32em; color: #7dd3fc; font-weight: 700; margin-bottom: 1rem; }
#nx-load .spin { position: relative; width: 132px; height: 132px; margin: 0 auto 1.2rem auto; display: flex; align-items: center; justify-content: center; }
#nx-load .r { position: absolute; inset: 0; border-radius: 50%; border: 4px solid transparent; border-top-color: #38bdf8; border-right-color: #6a8bff; animation: nxLSpin 1.1s linear infinite; }
#nx-load .r2 { inset: 11px; border-width: 3px; border-left-color: #a78bfa; border-bottom-color: #38bdf8; animation-duration: 1.8s; animation-direction: reverse; }
@keyframes nxLSpin { to { transform: rotate(360deg); } }
#nx-load img { width: 76px; height: 76px; border-radius: 18px; box-shadow: 0 0 26px rgba(56,130,255,.75); animation: nxLPulse 1.6s ease-in-out infinite; }
@keyframes nxLPulse { 0%,100% { transform: scale(1); } 50% { transform: scale(1.07); } }
#nx-load h2 { margin: 0; color: #fff; font-size: clamp(1.15rem, 3vw, 1.45rem); font-weight: 800; letter-spacing: .04em; }
#nx-load .msgs { position: relative; height: 26px; margin-top: .85rem; overflow: hidden; }
#nx-load .msgs span {
  position: absolute; left: 0; right: 0; color: #93c5fd; font-weight: 600; font-size: .96rem;
  opacity: 0; animation: nxLMsg 13.2s infinite;
}
@keyframes nxLMsg { 0% { opacity: 0; transform: translateY(8px); } 3%,14% { opacity: 1; transform: translateY(0); } 17%,100% { opacity: 0; transform: translateY(-6px); } }
#nx-load .bar { height: 6px; border-radius: 99px; margin-top: 1.15rem; background: rgba(255,255,255,.12); overflow: hidden; }
#nx-load .nx-percent { margin: .55rem auto 0; color: #e0f2fe; font-size: .82rem; font-weight: 700; letter-spacing: .04em; }
#nx-load .nx-percent-track { height: 5px; max-width: 250px; margin: .35rem auto 0; border-radius: 99px; background: rgba(255,255,255,.13); overflow: hidden; }
#nx-load .nx-percent-fill { height: 100%; border-radius: 99px; background: linear-gradient(90deg,#38bdf8,#a78bfa); transition: width .2s ease; }
#nx-load .bar span { display: block; height: 100%; width: 42%; border-radius: 99px; background: linear-gradient(90deg, #38bdf8, #6a8bff, #a78bfa); animation: nxLBar 1.5s ease-in-out infinite; }
@keyframes nxLBar { 0% { margin-left: -42%; } 100% { margin-left: 100%; } }
</style>
<div id="nx-load"><div class="box">
  <div class="brand">NEXORA SMART IMAGE LAB</div>
  <div class="spin"><div class="r"></div><div class="r r2"></div>__LOGO__</div>
  <div class="nx-percent"><span>__PERCENT__%</span> complete</div>
  <div class="nx-percent-track"><div class="nx-percent-fill" style="width:__PERCENT__%"></div></div>
  <h2>NEXORA IS WORKING ON YOUR IMAGE...</h2>
  <div class="msgs">
    <span style="animation-delay:0s">Analyzing your image...</span>
    <span style="animation-delay:2.2s">Optimizing image quality...</span>
    <span style="animation-delay:4.4s">Recovering image details...</span>
    <span style="animation-delay:6.6s">Enhancing sharpness and clarity...</span>
    <span style="animation-delay:8.8s">Processing AI restoration...</span>
    <span style="animation-delay:11.0s">Finalizing your enhanced image...</span>
  </div>
  <div class="bar"><span></span></div>
</div></div>
"""


def loading_html(percent: float = 3):
    logo = ""
    if logo_img is not None:
        small = logo_img.copy()
        small.thumbnail((180, 180), Image.LANCZOS)
        logo = f'<img src="{to_data_uri(small)}">'
    pct = max(0, min(100, int(round(float(percent)))))
    return (
        LOADING_TEMPLATE.replace("__LOGO__", logo)
        .replace("__PERCENT__", str(pct))
    )


def step_badge_html(text: str, pct: float = None):
    pct_txt = f" ({int(round(pct * 100))}%)" if pct is not None else ""
    return (
        '<div style="position:fixed;left:50%;bottom:24px;transform:translateX(-50%);z-index:1000005;'
        'background:rgba(15,28,77,.96);border:1px solid rgba(56,189,248,.65);border-radius:999px;'
        'padding:8px 20px;color:#e0f2fe;font:600 13px Segoe UI,sans-serif;'
        'box-shadow:0 8px 28px rgba(0,0,0,.55);max-width:90vw;text-align:center;">'
        f'⚡ {text}{pct_txt}</div>'
    )

def _processing_error_message(error):
    """Translate common processing failures into actionable, user-safe guidance."""
    detail = str(error or "Unknown processing error")
    lowered = detail.lower()
    if "memoryerror" in lowered or "out of memory" in lowered or "cannot allocate memory" in lowered:
        return (
            "Your computer ran out of available memory while processing this image. "
            "Try Original Resolution or 2x output, close other applications, and retry."
        )
    if "onnxruntime" in lowered or "pad node" in lowered or "executionprovider" in lowered:
        return (
            "The AI model could not complete this image. Retry with AI disabled or choose "
            "a smaller output. Professional Enhancement keeps its dedicated model isolated."
        )
    if "database" in lowered or "sqlite" in lowered or "disk is full" in lowered:
        return (
            "The image was processed, but NEXORA could not safely save its history record. "
            "Check available disk space and the local database, then retry."
        )
    if "decompression bomb" in lowered or "cannot identify image" in lowered or "image file is truncated" in lowered:
        return "NEXORA could not read this image safely. Try exporting it again as JPG or PNG and upload it once more."
    return "NEXORA could not finish this operation. Retry once; if it happens again, share the technical details below."


# ----------------------------------------------------------------------
# HTML Cards
# ----------------------------------------------------------------------
def hero_html():
    logo = ""
    if logo_img is not None:
        small = logo_img.copy()
        small.thumbnail((220, 220), Image.LANCZOS)
        logo = f'<img class="nx-hero-logo" src="{to_data_uri(small)}">'
    return (
        '<div class="nx-card nx-hero">' + logo + '<div>'
        f'<h1>{config.APP_NAME}</h1><p>{config.APP_TAGLINE}</p>'
        '<div class="nx-badges"><span>Real-ESRGAN AI</span><span>GFPGAN / CodeFormer</span>'
        '<span>Pro Studio & BG AI</span><span>4K Export</span></div>'
        '</div></div>'
    )


def score_color(score):
    return "#22c55e" if score >= 75 else ("#f59e0b" if score >= 50 else "#ef4444")


def analysis_card_html(info):
    score = info["score"]
    ring = f'conic-gradient({score_color(score)} {int(score * 3.6)}deg, rgba(255,255,255,.12) 0)'
    chips = "".join(
        f'<span class="nx-chip {lvl}"><i></i>{name}: <b>{val}</b></span>'
        for name, val, lvl in info["chips"]
    )
    sug = "".join(
        f'<li><span class="nx-ico">{ic}</span><div><b>{title}</b><br><small>{text}</small></div></li>'
        for ic, title, text in info["suggestions"]
    )
    profile = info.get("quality_profile", {})
    operations = profile.get("operations", [])
    plan_items = "".join(f"<li>{item}</li>" for item in operations)
    plan_html = (
        '<div style="margin-top:.85rem;padding:.75rem .9rem;border:1px solid rgba(145,175,220,.2);border-radius:12px">'
        f'<b>🧭 Recommended processing plan · {profile.get("processing_level", "Balanced")}</b>'
        f'<ul style="margin:.45rem 0 .35rem 1.1rem">{plan_items}</ul>'
        f'<small style="color:#9db4de">{profile.get("summary", "Target corrections to the measured image issues.")}</small>'
        '</div>'
    ) if profile else ""
    return (
        '<div class="nx-card"><div class="nx-top">'
        f'<div class="nx-score" style="background:{ring}"><div class="nx-score-in"><b>{score}</b><small>/ 100</small></div></div>'
        '<div><h3>🔬 AI Smart Image Analysis</h3>'
        '<span style="color:#9db4de;font-size:.86rem">Measured metrics & recommended operations</span></div></div>'
        f'<div style="margin-top:.7rem">{chips}</div>'
        f'<ul class="nx-sug">{sug}</ul>{plan_html}</div>'
    )


def result_summary_html(res):
    before, after = res["info"], res["after_info"]
    rows = ""
    for (name, v1, l1), (_, v2, l2) in zip(before["chips"], after["chips"]):
        rows += (
            f'<div class="nx-row"><span>{name}</span>'
            f'<span><span class="nx-{l1}">{v1}</span> &nbsp;➜&nbsp; <span class="nx-{l2}">{v2}</span></span></div>'
        )
    gain = after["score"] - before["score"]
    gain_txt = f"+{gain}" if gain >= 0 else str(gain)

    professional_eval = ""
    evaluation = res.get("quality_evaluation")
    if res.get("report", {}).get("mode") == config.PROFESSIONAL_MODE and evaluation:
        before_metrics = evaluation["before"]
        after_metrics = evaluation["after"]
        metric_rows = []
        for key, label in (
            ("sharpness", "Sharpness"),
            ("noise", "Noise estimate"),
            ("edge_detail", "Edge detail"),
        ):
            metric_rows.append(
                f'<div class="nx-row"><span>{label}</span>'
                f'<span>{before_metrics[key]:.2f} &nbsp;➜&nbsp; {after_metrics[key]:.2f}</span></div>'
            )
        resize_note = (
            "Enhanced image was normalized to the original dimensions for a fair comparison."
            if evaluation["enhanced_resized_for_comparison"]
            else "Both images were measured at the same dimensions."
        )
        signal_rows = "".join(
            f'<li>{signal}</li>' for signal in evaluation.get("signals", [])
        )
        assessment = evaluation.get(
            "assessment", "Review the original and enhanced images side by side."
        )
        professional_eval = (
            '<div style="margin-top:.75rem;padding:.7rem .85rem;border:1px solid rgba(145,175,220,.2);border-radius:12px">'
            '<b>Professional detail evaluation · same-resolution measurements</b>'
            + "".join(metric_rows)
            + f'<p style="margin:.55rem 0 .25rem"><b>{assessment}</b></p>'
            + f'<ul style="margin:.25rem 0 .45rem 1.1rem">{signal_rows}</ul>'
            + f'<small style="color:#9db4de">{resize_note} These metrics are diagnostic, not a guarantee of perceived quality. Higher sharpness or edge detail can also reflect oversharpening.</small>'
            + '</div>'
        )

    def cls(score):
        return "good" if score >= 75 else ("warn" if score >= 50 else "bad")

    return (
        '<div class="nx-card"><h3>📈 Measured Quality Comparison</h3>'
        f'<div class="nx-row"><span>Overall quality score</span>'
        f'<span><span class="nx-{cls(before["score"])}">{before["score"]}</span> &nbsp;➜&nbsp; '
        f'<span class="nx-{cls(after["score"])}">{after["score"]}</span>'
        f' &nbsp;<small style="color:#8fd9ff">({gain_txt})</small></span></div>{rows}{professional_eval}</div>'
    )


def stats_html(res):
    b, a = res["before"], res["after"]
    engine = "Two-Stage AI" if res["report"]["ai_used"] else "NEXORA OpenCV"
    professional_buffer = ""
    ai_meta = res.get("ai_meta") or {}
    if res.get("report", {}).get("mode") == config.PROFESSIONAL_MODE and ai_meta.get("output_bytes") is not None:
        buffer_mb = ai_meta["output_bytes"] / (1024.0 * 1024.0)
        professional_buffer = (
            f'<div class="nx-stat"><small>AI output buffer</small><b>{buffer_mb:.1f} MB</b></div>'
        )
        estimated_bytes = ai_meta.get("image_buffer_bytes_estimate")
        if estimated_bytes is not None:
            estimated_mb = estimated_bytes / (1024.0 * 1024.0)
            professional_buffer += (
                f'<div class="nx-stat"><small>Image-buffer estimate*</small><b>{estimated_mb:.1f} MB</b></div>'
            )
    return (
        '<div class="nx-stats">'
        f'<div class="nx-stat"><small>Original</small><b>{b.width} × {b.height}</b></div>'
        f'<div class="nx-stat"><small>Enhanced</small><b>{a.width} × {a.height}</b></div>'
        f'<div class="nx-stat"><small>Time</small><b>{res["secs"]:.1f}s</b></div>'
        f'<div class="nx-stat"><small>Engine</small><b>{engine}</b></div>'
        f'{professional_buffer}</div>'
        + (
            '<small style="color:#9db4de">*Image-buffer estimate excludes ONNX model memory and runtime activations.</small>'
            if professional_buffer else ""
        )
    )


def empty_state_html():
    return (
        '<div class="nx-steps">'
        '<div class="nx-step"><div class="n">📤</div><b>1. Upload</b><br><small>Supports PNG, JPG, JPEG and WEBP photos.</small></div>'
        '<div class="nx-step"><div class="n">🔬</div><b>2. Smart Analysis</b><br><small>Measures sharpness, noise, compression, brightness & faces.</small></div>'
        '<div class="nx-step"><div class="n">🚀</div><b>3. Two-Stage AI</b><br><small>Real-ESRGAN restoration + GFPGAN/CodeFormer face clarity + Pro Studio.</small></div>'
        '</div>'
    )


# ----------------------------------------------------------------------
# Remini-Style Interactive Before/After Comparison Viewer
# ----------------------------------------------------------------------
VIEWER_TEMPLATE = """
<style>
html, body { margin: 0; padding: 0; background: transparent; font-family: 'Segoe UI', Arial, sans-serif; color: #e8eefc; }
#wrap { max-width: __MAXW__px; margin: 0 auto; padding: 4px; background: transparent; }
#wrap:fullscreen, #wrap:-webkit-full-screen {
  max-width: 100vw !important; width: 100vw; height: 100vh; background: #050a1f;
  padding: 16px; box-sizing: border-box; display: flex; flex-direction: column; justify-content: center;
}
#wrap:fullscreen #stage, #wrap:-webkit-full-screen #stage {
  max-height: 82vh; width: auto; max-width: 96vw; margin: 0 auto;
}
#stage {
  position: relative; width: 100%; aspect-ratio: __AW__ / __AH__; overflow: hidden; border-radius: 18px;
  border: 2px solid #4f8cff; background: #000; cursor: grab; touch-action: none; user-select: none;
  box-shadow: 0 0 0 1px rgba(56,189,248,.25), 0 12px 36px rgba(20,60,200,.32);
}
#stage.drag { cursor: grabbing; }
#layer { position: absolute; inset: 0; transform-origin: 0 0; will-change: transform; }
#layer img { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain; pointer-events: none; -webkit-user-drag: none; }
#divider {
  position: absolute; top: 0; bottom: 0; left: 50%; width: 3px; margin-left: -1.5px;
  background: #ffffff; box-shadow: 0 0 10px rgba(0,0,0,.85); z-index: 4; cursor: ew-resize; touch-action: none;
}
#handle {
  position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%);
  width: 40px; height: 40px; border-radius: 50%;
  background: linear-gradient(135deg, #2563eb, #7c3aed); border: 2px solid #fff;
  box-shadow: 0 4px 16px rgba(0,0,0,.6); display: flex; align-items: center; justify-content: center;
  color: #fff; font: 700 14px sans-serif;
}
.tag {
  position: absolute; top: 10px; padding: 3px 11px; border-radius: 8px;
  background: rgba(5,10,31,.72); color: #fff; font: 700 11px sans-serif;
  pointer-events: none; z-index: 3; letter-spacing: .06em; border: 1px solid rgba(255,255,255,.18);
}
#zl {
  position: absolute; right: 10px; bottom: 10px; padding: 3px 11px; border-radius: 8px;
  background: rgba(5,10,31,.75); color: #cfe0ff; font: 700 12px sans-serif; z-index: 3; pointer-events: none;
}
#ctl { display: flex; align-items: center; gap: 7px; margin-top: 10px; flex-wrap: wrap; }
button {
  cursor: pointer; border: 1px solid rgba(120,170,255,.55);
  background: linear-gradient(145deg, #15276b, #0c1a47); color: #fff;
  border-radius: 10px; padding: 7px 12px; font: 600 13px sans-serif;
}
button:hover { background: linear-gradient(145deg, #1d3a9a, #122a70); border-color: #7dd3fc; }
input[type=range] { flex: 1; min-width: 120px; accent-color: #38bdf8; }
.hint { color: #8fa8dc; font-size: 12px; margin-top: 7px; text-align: center; }
</style>
<div id="wrap">
  <div id="stage">
    <div id="layer">
      <img id="after" src="__AFTER__">
      <img id="before" src="__BEFORE__">
    </div>
    <div id="divider"><div id="handle">⇄</div></div>
    <span class="tag" style="left:10px">ORIGINAL</span>
    <span class="tag" style="right:10px">ENHANCED</span>
    <span id="zl">100%</span>
  </div>
  <div id="ctl">
    <button id="zo" title="Zoom out">−</button>
    <button id="zi" title="Zoom in">+</button>
    <button id="z1">100%</button>
    <button id="z2">200%</button>
    <button id="z4">400%</button>
    <button id="zr">Reset</button>
    <button id="fs">⛶ Fullscreen</button>
    <input type="range" id="rg" min="0" max="100" value="50">
  </div>
  <div class="hint">Drag ⇄ divider to compare • Drag photo to pan • Scroll / pinch / use 100%–400% buttons to zoom</div>
</div>
<script>
(function () {
  var wrap = document.getElementById('wrap');
  var stage = document.getElementById('stage'), layer = document.getElementById('layer');
  var before = document.getElementById('before'), divider = document.getElementById('divider');
  var zl = document.getElementById('zl'), rg = document.getElementById('rg');
  var z = 1, tx = 0, ty = 0, p = 50, MAXZ = 8;

  function clamp() {
    var W = stage.clientWidth, H = stage.clientHeight;
    tx = Math.min(0, Math.max(W - W * z, tx));
    ty = Math.min(0, Math.max(H - H * z, ty));
  }

  function apply() {
    clamp();
    layer.style.transform = 'translate(' + tx + 'px,' + ty + 'px) scale(' + z + ')';
    var W = stage.clientWidth || 1;
    var stageX = (p / 100.0) * W;
    var layerPercent = ((stageX - tx) / (W * z)) * 100.0;
    layerPercent = Math.max(0, Math.min(100, layerPercent));
    before.style.clipPath = 'inset(0 ' + (100 - layerPercent) + '% 0 0)';
    divider.style.left = p + '%';
    rg.value = Math.round(p);
    zl.textContent = Math.round(z * 100) + '%';
  }

  function zoomAt(mx, my, nz) {
    nz = Math.min(MAXZ, Math.max(1, nz));
    tx = mx - (mx - tx) * (nz / z);
    ty = my - (my - ty) * (nz / z);
    z = nz;
    apply();
  }

  function setZoom(nz) {
    zoomAt(stage.clientWidth / 2, stage.clientHeight / 2, nz);
  }

  var divDrag = false;
  divider.addEventListener('pointerdown', function (e) {
    e.stopPropagation();
    divDrag = true;
    divider.setPointerCapture(e.pointerId);
  });
  divider.addEventListener('pointermove', function (e) {
    if (!divDrag) return;
    var r = stage.getBoundingClientRect();
    p = Math.max(0, Math.min(100, ((e.clientX - r.left) / r.width) * 100));
    apply();
  });
  divider.addEventListener('pointerup', function () { divDrag = false; });
  divider.addEventListener('pointercancel', function () { divDrag = false; });

  var drag = false, sx = 0, sy = 0;
  stage.addEventListener('pointerdown', function (e) {
    drag = true; sx = e.clientX; sy = e.clientY;
    stage.classList.add('drag');
    stage.setPointerCapture(e.pointerId);
  });
  stage.addEventListener('pointermove', function (e) {
    if (!drag) return;
    tx += e.clientX - sx; ty += e.clientY - sy;
    sx = e.clientX; sy = e.clientY;
    apply();
  });
  function end() { drag = false; stage.classList.remove('drag'); }
  stage.addEventListener('pointerup', end);
  stage.addEventListener('pointercancel', end);

  stage.addEventListener('wheel', function (e) {
    e.preventDefault();
    var r = stage.getBoundingClientRect();
    zoomAt(e.clientX - r.left, e.clientY - r.top, z * (e.deltaY < 0 ? 1.2 : 1 / 1.2));
  }, { passive: false });

  stage.addEventListener('dblclick', function (e) {
    var r = stage.getBoundingClientRect();
    if (z > 1.05) { z = 1; tx = 0; ty = 0; apply(); }
    else { zoomAt(e.clientX - r.left, e.clientY - r.top, 2); }
  });

  rg.addEventListener('input', function () { p = +rg.value; apply(); });
  document.getElementById('zi').onclick = function () { setZoom(z * 1.4); };
  document.getElementById('zo').onclick = function () { setZoom(z / 1.4); };
  document.getElementById('z1').onclick = function () { z = 1; tx = 0; ty = 0; apply(); };
  document.getElementById('z2').onclick = function () { setZoom(2); };
  document.getElementById('z4').onclick = function () { setZoom(4); };
  document.getElementById('zr').onclick = function () { z = 1; tx = 0; ty = 0; p = 50; apply(); };
  document.getElementById('fs').onclick = function () {
    if (!document.fullscreenElement && wrap.requestFullscreen) {
      wrap.requestFullscreen().catch(function () {});
    } else if (document.exitFullscreen) {
      document.exitFullscreen().catch(function () {});
    }
  };

  function fit() {
    try { window.frameElement.style.height = (document.body.scrollHeight + 8) + 'px'; } catch (e) {}
  }
  if (window.ResizeObserver) { new ResizeObserver(fit).observe(document.body); }
  window.addEventListener('load', fit);
  window.addEventListener('resize', apply);
  apply();
  fit();
})();
</script>
"""


def build_viewer(before: Image.Image, after: Image.Image):
    aw, ah = after.size
    # Embed the actual full-resolution images. A 1600px preview looks acceptable
    # when fitted to the page, but becomes visibly soft when the viewer is zoomed.
    # Keep the original dimensions so browser zoom reveals the real output pixels.
    max_w = int(min(1100, max(420, 740.0 * aw / max(1, ah))))
    html = (
        VIEWER_TEMPLATE
        .replace("__AFTER__", to_data_uri(after, "PNG"))
        .replace("__BEFORE__", to_data_uri(before, "JPEG", 93))
        .replace("__AW__", str(aw))
        .replace("__AH__", str(ah))
        .replace("__MAXW__", str(max_w))
    )
    height = int(min(max_w, 880) * ah / max(1, aw)) + 135
    return html, height


# ----------------------------------------------------------------------
# Theme, Welcome Splash & Persistent Remember-Me Auth Gate
# ----------------------------------------------------------------------
theme.apply_settings()
if st.session_state.get("s_splash", True):
    show_splash()
auth.require_login(logo_img)


# ----------------------------------------------------------------------
# Left Sidebar
# ----------------------------------------------------------------------
with st.sidebar:
    if logo_img is not None:
        st.image(logo_img, width=130)

    theme.sidebar_panel()
    auth.account_activity_panel()

    st.header("⚙️ Enhancement Tools")
    if st.button("✨ Professional AI", key="sb_professional_enhancement", type="primary", use_container_width=True):
        st.session_state.k_mode = config.PROFESSIONAL_MODE
        st.session_state.k_strength = 82
        st.session_state.k_size = "2x Upscaling"
        st.session_state.k_ai = True
        st.session_state.k_deblur = False
        st.session_state.k_gfpgan = False
        st.session_state.k_face = False
        st.session_state.k_face_light = 0
        st.session_state.k_hl = 48
        st.session_state.k_viv = 58
        st.session_state.k_clar = 82
        st.session_state.result = None
        st.session_state.proc_sig = None
        st.rerun()
    st.caption("Advanced AI deblurring, detail restoration and upscaling.")
    st.selectbox("Enhancement mode", list(config.MODES.keys()), key="k_mode")
    st.caption(config.MODES[st.session_state.k_mode])

    ultra_selected = st.session_state.k_mode == config.ULTRA_CLARITY_MODE
    if ultra_selected:
        # Ultra Clarity is a one-control workflow; AI is automatic with a safe
        # OpenCV fallback when ONNX Runtime or model files are unavailable.
        st.session_state.k_ai = True
        st.session_state.k_ultra_quality = "Laptop Optimized"
        st.slider(
            "Clarity Strength",
            min_value=0.40,
            max_value=1.00,
            step=0.05,
            key="k_ultra_strength",
            help="Controls how strongly AI restoration is blended with the original image. 0.75 is the natural default.",
        )
        st.caption("Automatic restoration: gentle cleanup, exposure balance, Real-ESRGAN detail recovery and optional face restoration when its model is installed.")
        st.selectbox(
            "Output resolution",
            config.SIZE_OPTIONS,
            key="k_size",
            help="Choose 2x, 4x or 4K export. Processing time depends on image size and CPU.",
        )
    else:
        st.slider("Strength", 0, 100, key="k_strength")
        st.selectbox(
            "Output resolution",
            config.SIZE_OPTIONS,
            key="k_size",
            help="2x Upscaling is fast on CPU. Choose 4K Export for up to 3840px output.",
        )
        fast_selected = st.session_state.k_mode == "Fast Enhancement"
        smart_selected = st.session_state.k_mode == config.SMART_MODE
        professional_selected = st.session_state.k_mode == config.PROFESSIONAL_MODE
        if professional_selected:
            # Professional AI uses the laptop-optimized model and natural face protection.
            st.session_state.k_professional_quality = "Laptop Optimized"
            st.caption(
                "Uses the laptop-friendly Real-ESRGAN model, stronger source protection on faces, "
                "and NAFNet only for severe blur to reduce processing time."
            )
        if st.session_state.k_mode == config.ULTRA_CLARITY_MODE:
            st.selectbox(
                "Ultra Clarity AI quality",
                ["Laptop Optimized", "Higher Quality (slower)"],
                key="k_ultra_quality",
                help="Laptop Optimized uses the small fast model. Higher Quality uses the larger Real-ESRGAN model only when at least 2.2 GB RAM is available.",
            )
            st.caption(
                "Ultra Clarity adds NAFNet AI deblurring for strongly blurred photos, "
                "then runs Real-ESRGAN and a natural detail/colour finish. Face reconstruction stays off."
            )
        st.toggle(
            "Optional face retouching",
            key="k_face",
            disabled=fast_selected or professional_selected,
            help="OFF by default. When enabled, local skin smoothing and sharpening can change facial texture. Professional Enhancement uses its own conservative face protection.",
        )
        st.slider(
            "Optional face lighting adjustment",
            0,
            100,
            key="k_face_light",
            disabled=(not st.session_state.k_face) or fast_selected or professional_selected,
            help="Changes facial-region brightness. Keep at 0 for strict preservation of the original face and skin tone.",
        )
    
        st.markdown("**🤖 AI Ultra Restore (Stage 1: Real-ESRGAN)**")
        ai_info = ai_status(st.session_state.get("k_ai_model"))
        AI_READY = ai_info.get("available", False)
    
        if AI_READY:
            if ai_info.get("loaded"):
                st.success(f"{ai_info['model_state']} • {ai_info['restoration_state']} ({ai_info.get('device', 'CPU')})")
            elif ai_info.get("ready"):
                st.success(f"{ai_info['restoration_state']} ({ai_info['model']}, {ai_info.get('device', 'CPU')})")
            else:
                st.info(f"{ai_info['model_state']} • {ai_info['restoration_state']}")
                if ai_info.get("note"):
                    st.caption(ai_info["note"])
            if not ai_info.get("loaded") and st.button("⚡ Verify / Preload AI Model", key="sb_preload_ai", use_container_width=True):
                with st.spinner(f"Loading {ai_info['model']}..."):
                    ok_load, msg_load = preload_check(st.session_state.get("k_ai_model"))
                    if ok_load:
                        st.rerun()
                    else:
                        st.error(msg_load)
        else:
            st.error(f"{ai_info['model_state']} • {ai_info['restoration_state']}")
            st.caption(str(ai_info.get("error", "Unknown AI error")))
    
        st.toggle(
            "Enable Real-ESRGAN AI",
            key="k_ai",
            disabled=(not AI_READY) or fast_selected or professional_selected,
            help="Smart Enhancement uses the fast AI model only when image analysis detects blur, low resolution or compression. Clean photos stay on the quick CPU pipeline. Turn off for OpenCV-only processing.",
        )
        st.selectbox("AI model", list(AI_MODELS.keys()), key="k_ai_model", disabled=(not AI_READY) or fast_selected or smart_selected or professional_selected)
        if smart_selected:
            st.caption("Smart Enhancement automatically uses the fast laptop model only when image analysis finds detail loss.")
        if professional_selected:
            st.caption("Professional Enhancement automatically uses the Best quality AI model. Other modes keep your selected AI model.")
    
        st.toggle(
            "AI Deblurring (NAFNet)",
            key="k_deblur",
            disabled=(not AI_READY) or fast_selected or professional_selected,
            help="For blurry photos, NEXORA automatically attempts NAFNet deblurring before Real-ESRGAN. Professional Enhancement uses its dedicated adaptive workflow without NAFNet.",
        )
        if st.session_state.k_deblur and AI_READY and not fast_selected and not deblur_ready():
            st.warning("NAFNet model (deblurring_nafnet_2025may.onnx, ~92 MB) is missing.")
            if st.button("⬇️ Download NAFNet (~92 MB)", key="sb_dl_deblur", use_container_width=True):
                with st.spinner("Downloading NAFNet ONNX model..."):
                    try:
                        download_deblur_model()
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Download failed: {exc}")
    
        # Preserved Left Sidebar Section: Optional Portrait GFPGAN (+ CodeFormer option)
        st.markdown("**🙂 Optional AI Face Reconstruction (Stage 2)**")
        st.toggle(
            "Optional Portrait GFPGAN / CodeFormer",
            key="k_gfpgan",
            disabled=(not AI_READY) or fast_selected or professional_selected,
            help="OFF by default to preserve your original facial identity. GFPGAN/CodeFormer can reconstruct facial details and may subtly change appearance. Professional Enhancement never runs Stage 2 face reconstruction.",
        )
        st.selectbox(
            "Face restoration model",
            FACE_MODELS,
            key="k_face_model",
            disabled=(not st.session_state.k_gfpgan) or fast_selected or professional_selected,
        )
        st.slider(
            "Face Restoration Strength",
            20,
            90,
            key="k_gfpgan_strength",
            disabled=(not st.session_state.k_gfpgan) or fast_selected,
            help="Controls blend strength to prevent artificial or plastic-looking skin.",
        )
        if "CodeFormer" in st.session_state.k_face_model:
            st.slider(
                "CodeFormer Identity Fidelity",
                20,
                100,
                key="k_codeformer_fidelity",
                disabled=(not st.session_state.k_gfpgan) or fast_selected or professional_selected,
                help="Higher fidelity may reduce reconstruction, but cannot guarantee identity preservation. Any face reconstruction can change appearance.",
            )
    
        sel_face_model = st.session_state.k_face_model
        if st.session_state.k_gfpgan and AI_READY and not fast_selected and not face_model_ready(sel_face_model):
            is_cf = "CodeFormer" in sel_face_model
            fname = "codeformer.onnx (~377 MB)" if is_cf else "GFPGANv1.4.onnx (~340 MB)"
            st.error(f"Missing face model: {fname} is not downloaded yet.")
            if st.button(f"⬇️ Download {sel_face_model}", key="sb_dl_face", use_container_width=True):
                with st.spinner(f"Downloading {fname}..."):
                    try:
                        if is_cf:
                            download_codeformer_model()
                        else:
                            download_gfpgan_model()
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Download failed: {exc}")
    
        with st.expander("🎛️ Fine-tune"):
            st.slider("Highlights", 0, 100, key="k_hl")
            st.slider("Color richness", 0, 100, key="k_viv")
            st.slider("Zoom clarity (detail)", 0, 100, key="k_clar")
    
    
    st.divider()
    st.caption(f"History images auto-delete after {config.RETENTION_HOURS} hours.")


# ----------------------------------------------------------------------
# Header & Main Navigation Tabs
# ----------------------------------------------------------------------
st.markdown(hero_html(), unsafe_allow_html=True)
overlay_slot = st.empty()
step_slot = st.empty()


def _set_processing_progress(value, text):
    """Update the loading-screen percentage and the existing Streamlit progress."""
    pct = max(0.0, min(1.0, float(value)))
    overlay_slot.markdown(loading_html(pct * 100), unsafe_allow_html=True)
    step_slot.progress(pct, text=text)


tab_enhance, tab_studio, tab_about, tab_history, tab_blur = st.tabs(
    ["✨ Enhance", "🎨 Pro Studio", "ℹ️ About", "🕘 History", "🌫️ AI Background Blur"]
)


# ----------------------------------------------------------------------
# TAB 1 - Enhance
# ----------------------------------------------------------------------
def _build_proc_signature(source_key, eff_scale, mode_override=None):
    ss = st.session_state
    selected_mode = mode_override or ss.k_mode
    return json.dumps(
        [
            source_key, selected_mode,
            int(round(float(ss.get("k_ultra_strength", 0.75)) * 100))
            if selected_mode == config.ULTRA_CLARITY_MODE else int(ss.k_strength),
            round(eff_scale, 3),
            bool(ss.k_face), int(ss.k_face_light), int(ss.k_hl), int(ss.k_viv),
            int(ss.k_clar), bool(ss.k_ai), ss.k_ai_model,
            (
                ss.get("k_ultra_quality", "Laptop Optimized")
                if selected_mode == config.ULTRA_CLARITY_MODE else None
            ),
            ss.get("k_professional_quality", "Best Quality"), bool(ss.k_deblur),
            bool(ss.k_gfpgan), ss.k_face_model, int(ss.k_gfpgan_strength),
            int(ss.k_codeformer_fidelity),
        ],
        sort_keys=True,
    )


def run_enhancement(
    processing_image, original, info, processing_scale, full_scale, name, source_key,
    mode_override=None,
):
    ss = st.session_state
    overlay_slot.markdown(loading_html(), unsafe_allow_html=True)
    _set_processing_progress(0.03, text="Starting NEXORA image processing...")

    try:
        mode = mode_override or ss.k_mode
        is_fast = mode == "Fast Enhancement"
        is_ultra = mode == "Ultra HD Enhancement"
        is_ultra_clarity = mode == config.ULTRA_CLARITY_MODE
        is_pro_ai = mode == "Professional AI Restoration"
        is_professional = mode == config.PROFESSIONAL_MODE
        # Smart Auto stays on its fast OpenCV path. It borrows a lightweight
        # natural-detail finish from Ultra Clarity, but never loads an ONNX model.
        # Heavy neural restoration remains exclusive to Ultra/Professional modes.
        is_smart_ai = False
        is_portrait_ai = (mode == "Portrait Enhancement") and smart_ai_needed(info)

        # Professional Enhancement never runs face reconstruction; its Stage 1
        # face-region protection is the identity-safety path for this mode.
        ultra_face_model = None
        if is_ultra_clarity:
            # Use an already-installed face model only; never download a 340-377 MB
            # model automatically on an 8 GB laptop.
            if codeformer_ready():
                ultra_face_model = "CodeFormer (Identity Fidelity)"
            elif gfpgan_ready():
                ultra_face_model = "GFPGAN v1.4"
        want_gfp = bool(ultra_face_model) if is_ultra_clarity else (
            False if (is_fast or is_professional or mode == config.SMART_MODE)
            else bool(ss.k_gfpgan)
        )
        use_gfp = want_gfp and face_model_ready(
            ultra_face_model if is_ultra_clarity else ss.k_face_model
        )

        # Smart Enhancement invokes AI selectively for genuine detail-loss
        # cases. It uses the fast model on the bounded processing image, with
        # face reconstruction and NAFNet disabled to control memory and time.
        use_ai = bool(
            ml_available()
            and (
                is_professional
                or is_smart_ai
                or (is_ultra_clarity and ss.get("k_ai", True))
                or ((is_ultra or is_pro_ai) and ss.get("k_ai", True))
            )
        )

        eff_scale = full_scale if is_professional else processing_scale
        sig = _build_proc_signature(source_key, eff_scale, mode_override=mode)
        if ss.get("result") is not None and ss.get("proc_sig") == sig:
            return True, None

        _set_processing_progress(0.08, text="Analyzing and preparing your image...")

        # Professional AI runs NAFNet before super-resolution only when the
        # analysis detects severe blur. Smart Enhancement deliberately skips
        # NAFNet and face reconstruction, using only the fast SR model.
        sharpness = float(info.get("sharp", 999.0) or 999.0)
        # Run the expensive NAFNet pass only for genuinely severe blur; moderate
        # softness is handled by the laptop-friendly Real-ESRGAN model.
        severe_blur = bool(info.get("very_blurry")) or sharpness < 35.0
        ultra_deblur = bool(is_ultra_clarity and use_ai and ultra_should_deblur(info))
        want_deblur = bool(
            use_ai and ((is_professional and severe_blur) or ultra_deblur)
        )
        deblur_download_note = None
        if want_deblur and not deblur_ready():
            try:
                overlay_slot.markdown(loading_html(8), unsafe_allow_html=True)
                step_slot.markdown(step_badge_html("Preparing NAFNet AI deblurring model..."), unsafe_allow_html=True)
                download_deblur_model(
                    progress=lambda frac: _set_processing_progress(
                        0.08 + 0.16 * max(0.0, min(1.0, float(frac))),
                        text=f"Downloading NAFNet model... {int(float(frac) * 100)}%",
                    )
                )
            except Exception as deblur_exc:
                deblur_download_note = (
                    "NAFNet deblurring could not be prepared; Real-ESRGAN and natural "
                    f"clarity enhancement will still run. Details: {deblur_exc}"
                )
        use_deblur = want_deblur and deblur_ready()

        ai_meta_box = {}
        upscaler = None
        if use_ai:
            if is_professional:
                model = "Fast (recommended for laptops)"
                if model not in AI_MODELS:
                    model = DEFAULT_MODEL
            elif mode == config.ULTRA_CLARITY_MODE:
                # Fast is the 8 GB default. The larger model is opt-in and
                # automatically falls back when available RAM is insufficient.
                requested_high_quality = ss.get("k_ultra_quality") == "Higher Quality (slower)"
                free_ram_mb = available_memory_mb()
                if requested_high_quality and free_ram_mb is not None and free_ram_mb >= 2200:
                    model = "Best quality (very slow)"
                else:
                    model = DEFAULT_MODEL
                    if requested_high_quality:
                        deblur_download_note = (
                            "Higher Quality AI was selected, but at least 2.2 GB free RAM "
                            "could not be confirmed. Ultra Clarity safely used the laptop model."
                        )
            elif mode == config.SMART_MODE:
                model = DEFAULT_MODEL
            else:
                model = ss.k_ai_model
            gfp_str = float(ss.k_gfpgan_strength) / 100.0
            cf_fid = float(ss.k_codeformer_fidelity) / 100.0
            f_model = ultra_face_model if is_ultra_clarity and ultra_face_model else ss.k_face_model
            _set_processing_progress(0.20, text=f"Loading AI model: {model}...")

            def _prog(frac, done, total):
                stage_txt = f"AI enhancement: tile {done}/{total}"
                if use_gfp and frac >= 0.99:
                    stage_txt = f"Stage 2: Restoring faces ({f_model})..."
                overall = 0.26 + 0.60 * max(0.0, min(1.0, float(frac)))
                _set_processing_progress(overall, text=stage_txt)

            def _run_ai(bgr, sc):
                out_bgr, meta = ml_upscale_detailed(
                    bgr,
                    sc,
                    model_name=model,
                    face_restore=use_gfp,
                    face_strength=(0.48 if is_ultra_clarity else gfp_str),
                    face_model=f_model,
                    fidelity=(0.92 if is_ultra_clarity else cf_fid),
                    ai_blend_strength=(
                        0.55 + 0.42 * float(ss.get("k_ultra_strength", 0.75))
                        if is_ultra_clarity else None
                    ),
                    deblur=use_deblur,
                    progress=_prog,
                    face_protection_blend=(
                        0.30 if is_professional and info.get("portrait") else None
                    ),
                    professional_optimization=(
                        is_professional
                        or (is_ultra_clarity and model == "Best quality (very slow)")
                    ),
                    # Use fewer, moderately larger Fast-model tiles in Ultra only.
                    # This reduces CPU call overhead on the user's 8 GB laptop.
                    tile_size=384 if is_ultra_clarity and model == DEFAULT_MODEL else None,
                )
                ai_meta_box["meta"] = meta
                return out_bgr

            upscaler = _run_ai
        else:
            _set_processing_progress(0.20, text=f"Applying {mode}...")

        t0 = time.time()
        enhance_input = (
            processing_image if not is_professional
            else (original if use_ai else processing_image)
        )
        enhanced, report = enhance_image(
            enhance_input,
            mode=mode,
            strength=(
                float(ss.get("k_ultra_strength", 0.75)) * 100.0
                if is_ultra_clarity else ss.k_strength
            ),
            scale=eff_scale,
            face_fix=False if (is_fast or is_professional) else ss.k_face,
            highlights=ss.k_hl,
            vividness=ss.k_viv,
            clarity=ss.k_clar,
            face_glow=0 if (is_fast or is_professional) else (info["recommended"].get("face_glow", 45) if ss.k_face else 0),
            face_light=0 if (is_fast or is_professional) else (ss.k_face_light if ss.k_face else 0),
            info=info,
            upscaler=upscaler,
        )

        missing_notes = []
        if deblur_download_note:
            missing_notes.append(deblur_download_note)
        elif want_deblur and not deblur_ready():
            missing_notes.append("NAFNet deblur model (deblurring_nafnet_2025may.onnx) is not installed.")
        ai_meta_result = ai_meta_box.get("meta") or {}
        if ai_meta_result.get("deblur_note"):
            missing_notes.append(ai_meta_result["deblur_note"])
        if want_gfp and not face_model_ready(ss.k_face_model):
            missing_notes.append(f"Face model ({ss.k_face_model}) is not installed yet — click Download in the sidebar.")
        if (is_ultra or is_pro_ai or is_ultra_clarity or ss.k_ai) and not ml_available():
            missing_notes.append("ONNX Runtime is unavailable; used OpenCV engine instead.")

        _set_processing_progress(0.90, text="Checking enhanced image quality...")
        after_info = analyze_image(enhanced)
        quality_evaluation = (
            compare_image_quality(original, enhanced)
            if is_professional else None
        )
        viewer_html, viewer_h = build_viewer(original, enhanced)
        _set_processing_progress(0.97, text="Finalizing enhanced image...")
        save_result(name, original, enhanced, mode, eff_scale)

        ss.result = {
            "before": original,
            "after": enhanced,
            "report": report,
            "ai_meta": ai_meta_box.get("meta"),
            "ai_requested": use_ai,
            "ai_skipped_reason": (
                (
                    "Smart Enhancement uses the fast CPU image-processing pipeline by design. "
                    "Choose Professional AI when you need neural super-resolution."
                    if mode == config.SMART_MODE else
                    "Image analysis found no restoration issue requiring AI; the lighter OpenCV workflow was used."
                )
                if (ss.k_ai and ml_available() and mode in (config.SMART_MODE, "Portrait Enhancement")
                    and not (is_smart_ai or is_portrait_ai or want_gfp or ss.k_deblur)) else None
            ),
            "missing_notes": missing_notes,
            "secs": time.time() - t0,
            "name": name,
            "info": info,
            "after_info": after_info,
            "quality_evaluation": quality_evaluation,
            "viewer_html": viewer_html,
            "viewer_h": viewer_h,
        }
        ss.proc_sig = sig
        gc.collect()
        return True, None
    except Exception as exc:
        return False, str(exc)
    finally:
        step_slot.empty()
        overlay_slot.empty()


with tab_enhance:
    st.markdown(
        '<div class="nx-workflow">'
        '<div class="nx-workflow-step"><span class="n">1</span><div><b>Upload & analyze</b><small>Choose a supported photo and review its quality report.</small></div></div>'
        '<div class="nx-workflow-step"><span class="n">2</span><div><b>Enhance & compare</b><small>Select a mode, process the image, and inspect the full-resolution result.</small></div></div>'
        '<div class="nx-workflow-step"><span class="n">3</span><div><b>Download & revisit</b><small>Export your image or find it in your private 48-hour history.</small></div></div>'
        '</div>',
        unsafe_allow_html=True,
    )
    uploaded = st.file_uploader(
        "Upload a photo (PNG, JPG, JPEG, WEBP)",
        type=config.ALLOWED_TYPES,
        key="enh_upload",
    )

    if uploaded is None:
        st.session_state.upload_original = None
        st.session_state.upload_original_key = None
        st.session_state.upload_preview = None
        st.session_state.upload_processing = None
        st.session_state.upload_derivatives_key = None
        st.session_state.result = None
        st.session_state.source_key = None
        st.session_state.analysis = None
        st.session_state.proc_sig = None
        st.markdown(empty_state_html(), unsafe_allow_html=True)
    elif uploaded.size > config.MAX_UPLOAD_MB * 1024 * 1024:
        # Do not retain a previous full-resolution result while an invalid
        # oversized upload is selected.
        st.session_state.upload_original = None
        st.session_state.upload_original_key = None
        st.session_state.upload_preview = None
        st.session_state.upload_processing = None
        st.session_state.upload_derivatives_key = None
        st.session_state.result = None
        st.session_state.source_key = None
        st.session_state.analysis = None
        st.session_state.proc_sig = None
        gc.collect()
        st.error(f"File exceeds {config.MAX_UPLOAD_MB} MB limit.")
    else:
        # Hash the uploaded bytes so two different photos with the same name
        # and file size cannot accidentally reuse one another's cached original.
        upload_digest = hashlib.sha256(uploaded.getbuffer()).hexdigest()
        key = f"{uploaded.name}-{uploaded.size}-{upload_digest}"
        if st.session_state.source_key != key:
            st.session_state.source_key = key
            st.session_state.upload_original = None
            st.session_state.upload_original_key = None
            st.session_state.upload_preview = None
            st.session_state.upload_processing = None
            st.session_state.upload_derivatives_key = None
            st.session_state.result = None
            st.session_state.analysis = None
            st.session_state.proc_sig = None

        try:
            # Keep one decoded original per uploaded file in this user session.
            # The enhancement result can safely reference the same PIL object,
            # avoiding a second full-resolution decode after Streamlit reruns.
            if (
                st.session_state.get("upload_original_key") != key
                or st.session_state.get("upload_original") is None
            ):
                original = load_image(uploaded)
                st.session_state.upload_original = original
                st.session_state.upload_original_key = key
            else:
                original = st.session_state.upload_original

            if (
                st.session_state.get("upload_derivatives_key") != key
                or st.session_state.get("upload_preview") is None
                or st.session_state.get("upload_processing") is None
            ):
                st.session_state.upload_preview = create_preview_image(original)
                st.session_state.upload_processing = create_processing_image(original)
                st.session_state.upload_derivatives_key = key

            preview_image = st.session_state.upload_preview
            processing_image = st.session_state.upload_processing
        except Exception as exc:
            st.error(f"Could not read this image: {exc}")
            original = None
            preview_image = None
            processing_image = None
            st.session_state.upload_preview = None
            st.session_state.upload_processing = None
            st.session_state.upload_derivatives_key = None

        if original is not None:
            w, h = original.size
            process_w, process_h = processing_image.size
            if st.session_state.analysis is None:
                with st.spinner("Running AI Smart Image Analysis..."):
                    st.session_state.analysis = analyze_image(processing_image)
            info = st.session_state.analysis

            # Keep analysis/classic processing bounded, but calculate a separate
            # output scale for the original-resolution adaptive AI path.
            processing_scale = target_scale(st.session_state.k_size, process_w, process_h)
            full_scale = target_scale(st.session_state.k_size, w, h)
            mode = st.session_state.k_mode
            is_fast = mode == "Fast Enhancement"
            will_portrait_ai = (mode == "Portrait Enhancement") and smart_ai_needed(info)
            will_want_gfp = False if is_fast else bool(st.session_state.k_gfpgan)
            # Smart Enhancement stays on the fast CPU pipeline; only dedicated
            # AI modes load ONNX models and consume the extra CPU/RAM.
            will_use_ai = bool(
                ml_available()
                and (
                    mode == config.PROFESSIONAL_MODE
                    or (mode == config.ULTRA_CLARITY_MODE and st.session_state.get("k_ai", True))
                    or ((mode in ("Ultra HD Enhancement", "Professional AI Restoration"))
                        and st.session_state.get("k_ai", True))
                )
            )
            display_scale = full_scale if will_use_ai else processing_scale
            display_w, display_h = (w, h) if will_use_ai else (process_w, process_h)
            out_w = int(round(display_w * display_scale))
            out_h = int(round(display_h * display_scale))

            if st.session_state.result is None:
                c1, c2 = st.columns([1, 1.1], gap="large")
                with c1:
                    st.image(preview_image, caption=f"Original Photo • {w} × {h}px", use_container_width=True)
                with c2:
                    st.markdown(analysis_card_html(info), unsafe_allow_html=True)
                    st.caption(f"Target output: **{out_w} × {out_h}px** • Mode: **{st.session_state.k_mode}**")
                    if info.get("portrait") and info.get("blurry") and not st.session_state.k_gfpgan:
                        st.info("💡 Blurry face detected. Face reconstruction is OFF by default. AI upscaling can still synthesize small facial details; GFPGAN / CodeFormer may change facial appearance.")
                    b1, b2 = st.columns(2)
                    with b1:
                        st.button("🎯 Use recommended settings", on_click=apply_recommended, use_container_width=True)
                    with b2:
                        go = st.button("✨ Enhance Image", type="primary", use_container_width=True)

                if go:
                    ok, err = run_enhancement(
                        processing_image, original, info,
                        processing_scale, full_scale, uploaded.name, key
                    )
                    if ok:
                        st.rerun()
                    else:
                        st.error(_processing_error_message(err))
                        with st.expander("Technical details (for troubleshooting)"):
                            st.code(str(err)[:3000])

            res = st.session_state.result
            if res is not None:
                st.success("Your image has been successfully enhanced by NEXORA!")
                rep = res["report"]
                ai_meta = res.get("ai_meta")

                if res.get("ai_skipped_reason"):
                    st.info(res["ai_skipped_reason"])

                if res.get("ai_requested"):
                    if rep["ai_used"] and ai_meta:
                        s1 = f"Stage 1: Real-ESRGAN ({ai_meta['model_file']})"
                        if ai_meta.get("deblur_used"):
                            s1 += " + NAFNet Deblur"
                        s1 += f" [Δ={ai_meta.get('stage1_pixel_diff', 0)}]"

                        if ai_meta.get("faces_restored", 0) > 0:
                            s2 = (
                                f"Stage 2: {ai_meta.get('face_model')} "
                                f"({ai_meta['faces_restored']}/{ai_meta.get('faces_detected', 0)} face restored, "
                                f"Δ={ai_meta.get('stage2_pixel_diff', 0)})"
                            )
                        else:
                            s2 = "Stage 2: Off / Not Applied"

                        st.info(f"**AI Processing: Completed** ({res['secs']:.1f}s) — {s1} • {s2}")
                        if ai_meta.get("professional_optimization"):
                            diag_memory = ai_meta.get("professional_available_memory_mb")
                            diag_memory_text = (
                                f"{diag_memory} MB available"
                                if diag_memory is not None else "not reported"
                            )
                            st.caption(
                                "Professional diagnostics — "
                                f"tile: {ai_meta.get('selected_tile_size', 'n/a')} px • "
                                f"tiles: {ai_meta.get('tile_count', 'n/a')} • "
                                f"model load: {ai_meta.get('model_load_seconds', 'n/a')} s • "
                                f"tile inference: {ai_meta.get('tile_inference_seconds', 'n/a')} s • "
                                f"memory before AI: {diag_memory_text} • "
                                f"ONNX threads: {ai_meta.get('ort_intra_op_threads', 'n/a')}"
                            )
                        if ai_meta.get("gfpgan_note"):
                            st.warning(ai_meta["gfpgan_note"])
                    else:
                        st.error(f"**AI Processing: Failed** — {rep.get('ai_error') or 'Model unavailable'}; OpenCV fallback used.")

                if rep.get("mode") == config.ULTRA_CLARITY_MODE:
                    # A transparent, Ultra-only report: show the stages that
                    # actually ran, without performing extra image processing.
                    with st.expander("🔍 Ultra Clarity Quality Report", expanded=False):
                        ai_ran = bool(rep.get("ai_used") and ai_meta)
                        report_engine = "Real-ESRGAN AI" if ai_ran else "OpenCV fallback"
                        st.write(f"**Processing engine:** {report_engine}")
                        st.write(f"**Processing time:** {res.get('secs', 0.0):.1f} seconds")
                        st.write(
                            f"**Output dimensions:** {res['after'].width} × "
                            f"{res['after'].height} px"
                        )
                        if ai_ran:
                            st.write(f"**AI model:** {ai_meta.get('model_file', 'Not reported')}")
                            st.write(
                                f"**AI blend strength:** "
                                f"{ai_meta.get('ai_blend', 'Not reported')}"
                            )
                            st.write(
                                f"**Face regions protected:** "
                                f"{ai_meta.get('stage1_faces_protected', 0)}"
                            )
                            st.write(
                                f"**Face restoration:** "
                                f"{ai_meta.get('face_model') or 'Not applied'} "
                                f"({ai_meta.get('faces_restored', 0)} restored / "
                                f"{ai_meta.get('faces_detected', 0)} detected)"
                            )
                            st.write(
                                f"**AI deblurring:** "
                                f"{'Applied' if ai_meta.get('deblur_used') else 'Not required / unavailable'}"
                            )
                            if ai_meta.get("gfpgan_note"):
                                st.caption(ai_meta["gfpgan_note"])
                            if ai_meta.get("deblur_note"):
                                st.caption(ai_meta["deblur_note"])
                        else:
                            st.caption(
                                "ONNX AI was unavailable or did not complete; the OpenCV fallback "
                                "was used. No neural restoration is claimed for this result."
                            )
                        st.caption(
                            "These details describe the processing path and measured output size; "
                            "they do not guarantee that every lost detail was recovered."
                        )

                for note in res.get("missing_notes", []):
                    st.warning(note)

                components.html(res["viewer_html"], height=res["viewer_h"])
                st.markdown(stats_html(res), unsafe_allow_html=True)

                d1, d2 = st.columns(2)
                stem = Path(res["name"]).stem
                with d1:
                    st.download_button(
                        "⬇️ Download Full-Res PNG",
                        data=image_download_factory(res["after"], "PNG"),
                        file_name=f"{stem}_nexora.png",
                        mime="image/png",
                        type="primary",
                        use_container_width=True,
                    )
                with d2:
                    st.download_button(
                        "⬇️ Download JPEG (High Quality)",
                        data=image_download_factory(res["after"], "JPEG"),
                        file_name=f"{stem}_nexora.jpg",
                        mime="image/jpeg",
                        use_container_width=True,
                    )

                st.markdown(result_summary_html(res), unsafe_allow_html=True)

                if st.button("🔄 Try other settings", use_container_width=False):
                    st.session_state.result = None
                    st.session_state.proc_sig = None
                    st.rerun()


# ----------------------------------------------------------------------
# TAB 2 - Pro Studio
# ----------------------------------------------------------------------
with tab_studio:
    edit_studio.render(
        viewer_builder=build_viewer,
        load_image=load_image,
        enhanced_result=st.session_state.get("result"),
    )


# ----------------------------------------------------------------------
# TAB 3 - About
# ----------------------------------------------------------------------
with tab_about:
    st.markdown(
        '<div class="nx-card">'
        '<h3>ℹ️ About NEXORA Smart Image Lab</h3>'
        '<p style="color:#d6e3ff;margin:0;line-height:1.6">'
        'NEXORA SMART IMAGE LAB is an AI-powered image enhancement and processing platform designed to '
        'improve image quality, restore details, separate backgrounds with AI, and provide a simple professional photo-editing experience.'
        '</p></div>',
        unsafe_allow_html=True,
    )

    c_left, c_right = st.columns(2, gap="large")
    with c_left:
        st.markdown(
            """
            <div class="nx-card">
              <h3>🛠️ Section 1: How This App Was Made</h3>
              <ul style="color:#cfdcf7;line-height:1.75;padding-left:1.2rem;margin:0">
                <li>NEXORA is a BSCS Final Year Project.</li>
                <li>Developed using Python.</li>
                <li>Streamlit is used to build the application interface.</li>
                <li>Pillow and OpenCV are used for image processing.</li>
                <li>AI-based image enhancement uses pretrained models such as Real-ESRGAN, NAFNet, GFPGAN, CodeFormer, and U2-Net.</li>
                <li>Visual Studio Code is used for development.</li>
                <li>GitHub is used for source-code management.</li>
                <li>Streamlit Community Cloud is used for hosting.</li>
                <li>The responsive web interface supports desktop and mobile browsers.</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c_right:
        st.markdown(
            """
            <div class="nx-card">
              <h3>📖 Section 2: How To Use The App</h3>
              <ol style="color:#cfdcf7;line-height:1.75;padding-left:1.25rem;margin:0">
                <li>Create an account or log in (with Remember Me support).</li>
                <li>Upload an image.</li>
                <li>Choose an enhancement mode or open Pro Studio.</li>
                <li>Keep face reconstruction disabled for strict identity preservation; optional GFPGAN / CodeFormer may change facial appearance.</li>
                <li>Preview the result and compare before/after up to 400%.</li>
                <li>Download the final PNG, JPEG, or WEBP image.</li>
              </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### 🧩 Section 3: Technologies Used")
    st.markdown(
        """
        <div class="nx-tech-grid">
          <div class="nx-tech"><b>🐍 Python</b><small>Core application architecture, data processing, and AI orchestration.</small></div>
          <div class="nx-tech"><b>🎈 Streamlit</b><small>Interactive web UI, responsive workspace, and Streamlit Community Cloud hosting.</small></div>
          <div class="nx-tech"><b>👁️ OpenCV & NumPy</b><small>YuNet 5-point face alignment, sharpness, blur, denoising, and pixel analysis.</small></div>
          <div class="nx-tech"><b>🖼️ Pillow (PIL)</b><small>EXIF orientation handling, transparent RGBA PNG support, and high-res export.</small></div>
          <div class="nx-tech"><b>🤖 ONNX Runtime AI</b><small>Real-ESRGAN, NAFNet deblurring, GFPGAN / CodeFormer face AI, and U2-Net segmentation.</small></div>
          <div class="nx-tech"><b>🗄️ SQLite & bcrypt</b><small>Secure password hashing, Remember Me token sessions, login history, and 48h cleanup.</small></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.info(
        "Storage note: local SQLite accounts and history are suitable for local/demo use. "
        "Streamlit Community Cloud local files are not permanent; production accounts and "
        "history require managed database and image storage."
    )
    st.caption("BSCS Final Year Project • NUML University, Peshawar Campus")


# ----------------------------------------------------------------------
# TAB 4 - History
# ----------------------------------------------------------------------
with tab_history:
    st.subheader("🕘 Your Enhancement History")
    st.caption(
        f"Showing history for **{auth.current_display_name()}**. "
        f"Files are automatically deleted after {config.RETENTION_HOURS} hours."
    )

    if st.button("🩺 Check local database health", key="history_db_health"):
        health = database.health_check()
        if health.get("ok"):
            st.success("SQLite integrity check passed and required tables are available.")
        else:
            st.error("Database health check needs attention.")
            st.json({k: v for k, v in health.items() if k != "database_path"})

    records = database.get_history(limit=15, owner=auth.current_owner())
    if not records:
        st.info("No enhanced photos in your account yet.")
    else:
        cols = st.columns(3)
        for i, rec in enumerate(records):
            with cols[i % 3]:
                st.markdown('<div class="hist-card">', unsafe_allow_html=True)
                orig_path = Path(rec["original_path"])
                enhanced_path = Path(rec["enhanced_path"])

                if enhanced_path.exists():
                    show_orig = st.toggle("Show original", value=False, key=f"horig_{rec['id']}")
                    target_path = orig_path if (show_orig and orig_path.exists()) else enhanced_path
                    try:
                        st.image(history_thumb(str(target_path), target_path.stat().st_mtime), use_container_width=True)
                    except Exception:
                        st.warning("This history image cannot be previewed. You can delete this record and upload the original again.")
                    st.write(f"**{rec['original_name']}**")

                    dims = (
                        f"{rec['output_width']}×{rec['output_height']}px"
                        if rec["output_width"] and rec["output_height"]
                        else f"{rec['scale']}x"
                    )
                    st.caption(f"Mode: {rec['mode']} • Output: {dims}")
                    st.caption(f"Processed: {rec['created_at']}")

                    try:
                        left = datetime.fromisoformat(rec["expires_at"]) - datetime.now()
                        hrs = max(0, int(left.total_seconds() // 3600))
                        st.caption(f"⏳ Auto-deletes in ~{hrs}h")
                    except Exception:
                        pass

                    b1, b2 = st.columns(2)
                    mime = "image/png" if enhanced_path.suffix.lower() == ".png" else "image/jpeg"
                    with b1:
                        st.download_button(
                            "⬇️ Download",
                            data=file_download_factory(enhanced_path),
                            file_name=f"{Path(rec['original_name']).stem}_nexora{enhanced_path.suffix}",
                            mime=mime,
                            key=f"dl_{rec['id']}",
                            use_container_width=True,
                        )
                    with b2:
                        if st.button("🗑️ Delete", key=f"del_{rec['id']}", use_container_width=True):
                            database.delete_record(rec["id"], owner=auth.current_owner())
                            st.rerun()
                else:
                    st.caption("Image files expired or removed.")
                st.markdown("</div>", unsafe_allow_html=True)

# ----------------------------------------------------------------------
# TAB 5 - AI Background Blur
# ----------------------------------------------------------------------
with tab_blur:
    st.markdown(
        '<div class="nx-card"><h3>🌫️ AI Background Blur</h3>'
        '<p style="color:#cfdcf7;margin:0;line-height:1.6">'
        'Keep the main subject sharp while adding a natural, adjustable blur to the background. '
        'This tool is separate from Smart Enhancement and never changes the enhancement result automatically.'
        '</p></div>',
        unsafe_allow_html=True,
    )

    blur_source_result = st.session_state.get("result")
    blur_original = st.session_state.get("upload_original")
    if blur_source_result is None and blur_original is None:
        st.info("Upload a photo in the Enhance tab first. You can then blur its background here.")
    else:
        source_options = ["Enhanced image"] if blur_source_result is not None else ["Uploaded original"]
        if blur_original is not None and blur_source_result is not None:
            source_options = ["Enhanced image", "Uploaded original"]
        source_choice = st.radio(
            "Choose the image to process",
            source_options,
            horizontal=True,
            key="ai_bg_blur_source_choice",
        )
        blur_source = (
            blur_source_result["after"]
            if source_choice == "Enhanced image" and blur_source_result is not None
            else blur_original
        )
        blur_signature = (
            source_choice,
            tuple(blur_source.size) if blur_source is not None else None,
            st.session_state.get("source_key"),
        )
        if st.session_state.get("ai_bg_blur_signature") != blur_signature:
            st.session_state.ai_bg_blur_signature = blur_signature
            st.session_state.ai_bg_blur_result = None

        intensity = st.slider(
            "Background blur intensity",
            min_value=0,
            max_value=50,
            value=22,
            step=1,
            help="0 = no blur, 10 = subtle, 22 = natural portrait blur, 35–50 = strong blur.",
            key="ai_bg_blur_intensity",
        )
        st.caption("AI segmentation identifies the subject. Fine hair and complex edges may need a little manual review.")
        if blur_source is not None:
            c_before, c_after = st.columns(2, gap="large")
            with c_before:
                st.image(blur_source, caption=f"Source • {blur_source.width} × {blur_source.height}px", use_container_width=True)

            if st.button("✨ Apply AI Background Blur", type="primary", use_container_width=True, key="apply_ai_bg_blur"):
                try:
                    from segmentation_engine import (
                        apply_background_blur,
                        download_seg_model,
                        predict_subject_mask,
                        seg_available,
                    )
                    if not seg_available():
                        st.error("AI segmentation is unavailable. Install ONNX Runtime with: python -m pip install onnxruntime")
                    else:
                        progress = st.progress(0, text="Preparing AI background segmentation...")
                        download_seg_model(progress=lambda p: progress.progress(min(0.35, float(p) * 0.35), text="Downloading compact AI segmentation model..."))
                        progress.progress(0.45, text="Detecting the main subject...")
                        rgb = np.asarray(blur_source.convert("RGB"), dtype=np.uint8)
                        subject_mask = predict_subject_mask(rgb, edge_feather=4)
                        progress.progress(0.75, text="Applying natural background blur...")
                        blurred = apply_background_blur(rgb, subject_mask, blur_intensity=intensity)
                        st.session_state.ai_bg_blur_result = Image.fromarray(blurred, mode="RGB")
                        progress.progress(1.0, text="Background blur complete.")
                        del rgb, subject_mask, blurred
                        gc.collect()
                except Exception as exc:
                    st.error(f"Background blur could not be completed: {exc}")

            blur_output = st.session_state.get("ai_bg_blur_result")
            if blur_output is not None:
                with c_after:
                    st.image(blur_output, caption="AI Background Blur • Subject kept sharp", use_container_width=True)
                st.download_button(
                    "⬇️ Download blurred PNG",
                    data=image_download_factory(blur_output, "PNG"),
                    file_name=f"{Path(blur_source_result['name']).stem if source_choice == 'Enhanced image' and blur_source_result else 'nexora'}_background_blur.png",
                    mime="image/png",
                    type="primary",
                    use_container_width=True,
                    key="download_ai_bg_blur",
                )
        else:
            st.info("Upload a photo in the Enhance tab to begin.")

