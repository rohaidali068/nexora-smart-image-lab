"""
NEXORA Smart Image Lab - app.py
Fast, responsive AI Photo Enhancement, Deblurring, Super-Resolution & Pro Studio Platform
Run locally with:  python -m streamlit run app.py
"""
import base64
import gc
import io
import time
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageDraw, ImageFont, ImageOps

import auth
import config
import database
import edit_studio
import segmentation_engine
import theme
from enhancement_engine import analyze_image, enhance_image

# Real AI engines: Real-ESRGAN ONNX + NAFNet Deblur ONNX + Optional Portrait GFPGAN ONNX
try:
    from ml_engine import (
        DEFAULT_MODEL,
        MODELS as AI_MODELS,
        ai_status,
        deblur_ready,
        download_deblur_model,
        download_gfpgan_model,
        gfpgan_ready,
        ml_available,
        ml_upscale_detailed,
    )
    AI_IMPORT_ERROR = None
except Exception as e:
    AI_IMPORT_ERROR = str(e)
    AI_MODELS = {"Fast (recommended for laptops)": {}}
    DEFAULT_MODEL = "Fast (recommended for laptops)"

    def ml_available():
        return False

    def deblur_ready():
        return False

    def gfpgan_ready():
        return False

    def download_deblur_model(progress=None):
        raise RuntimeError(AI_IMPORT_ERROR)

    def download_gfpgan_model(progress=None):
        raise RuntimeError(AI_IMPORT_ERROR)

    def ml_upscale_detailed(bgr, scale, model_name=None, **kwargs):
        raise RuntimeError(f"AI module could not load: {AI_IMPORT_ERROR}")

    def ai_status(model_name=None):
        return {
            "available": False,
            "error": AI_IMPORT_ERROR,
            "device": "CPU",
            "gfpgan_ready": False,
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


# ----------------------------------------------------------------------
# Page setup & Responsive Dark Navy/Blue/Purple Theme CSS
# ----------------------------------------------------------------------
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
.nx-ok { display: flex; align-items: center; gap: 12px; }
.nx-ok .big { font-size: 1.75rem; }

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

DEFAULTS = {
    "k_mode": config.SMART_MODE,
    "k_strength": 60,
    "k_size": "2x Upscaling",
    "k_face": True,
    "k_face_light": 45,
    "k_hl": 45,
    "k_viv": 45,
    "k_clar": 50,
    "k_ai": False,
    "k_ai_model": DEFAULT_MODEL,
    "k_deblur": False,
    "k_gfpgan": False,
    "k_gfpgan_strength": 70,
    "k_bg_bokeh": False,
}
for _k, _v in DEFAULTS.items():
    st.session_state.setdefault(_k, _v)

if st.session_state.k_mode not in config.MODES:
    st.session_state.k_mode = config.SMART_MODE
if st.session_state.k_size not in config.SIZE_OPTIONS:
    st.session_state.k_size = "2x Upscaling"
if st.session_state.k_ai_model not in AI_MODELS:
    st.session_state.k_ai_model = DEFAULT_MODEL


# ----------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------
def load_image(file) -> Image.Image:
    img = Image.open(file)
    fmt = (img.format or "").upper()
    if fmt and fmt not in ("JPEG", "JPG", "PNG", "WEBP", "MPO"):
        raise ValueError(f"Unsupported format ({fmt}). Please upload PNG, JPG, JPEG, or WEBP.")
    img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail((config.MAX_INPUT_SIDE, config.MAX_INPUT_SIDE), Image.LANCZOS)
    return img


def image_to_bytes(img: Image.Image, fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    if fmt.upper() in ("JPG", "JPEG"):
        img.convert("RGB").save(buf, "JPEG", quality=94, subsampling=0)
    else:
        img.save(buf, "PNG", compress_level=1)
    return buf.getvalue()


def to_data_uri(img: Image.Image, fmt: str = "JPEG", quality: int = 88) -> str:
    buf = io.BytesIO()
    if fmt.upper() == "PNG":
        img.convert("RGB").save(buf, "PNG", compress_level=1)
        mime = "image/png"
    else:
        img.convert("RGB").save(buf, "JPEG", quality=quality, subsampling=0)
        mime = "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode()


def target_scale(size_label, w, h):
    if size_label in ("2x Upscaling", "2x bigger"):
        s = 2.0
    elif size_label in ("4x Upscaling", "4x bigger"):
        s = 4.0
    elif size_label in ("4K Export", "4K Ultra HD"):
        s = config.UHD_SIDE / float(max(w, h))
    else:
        s = 1.0
    return max(1.0, min(s, config.MAX_OUTPUT_SIDE / float(max(w, h))))


def save_result(name, before, after, mode, scale):
    rid = uuid.uuid4().hex[:10]
    original_path = config.UPLOAD_DIR / f"{rid}_original.jpg"
    enhanced_path = config.OUTPUT_DIR / f"{rid}_enhanced.jpg"
    before.save(original_path, "JPEG", quality=92)
    after.save(enhanced_path, "JPEG", quality=94, subsampling=0)
    database.add_record(
        name,
        mode,
        int(round(scale)),
        str(original_path),
        str(enhanced_path),
        owner=auth.current_owner(),
        output_width=after.width,
        output_height=after.height,
    )


@st.cache_data(show_spinner=False, max_entries=80)
def history_thumb(path_str, mtime):
    im = Image.open(path_str)
    im.draft("RGB", (700, 700))
    im = im.convert("RGB")
    im.thumbnail((640, 640), Image.LANCZOS)
    return im


def apply_recommended():
    info = st.session_state.get("analysis")
    if not info:
        return
    rec = info["recommended"]
    st.session_state.k_mode = rec["mode"] if rec["mode"] in config.MODES else config.SMART_MODE
    st.session_state.k_strength = rec["strength"]
    st.session_state.k_size = rec["size"] if rec["size"] in config.SIZE_OPTIONS else "2x Upscaling"
    st.session_state.k_face = rec["faces"]
    st.session_state.k_face_light = rec.get("face_light", 45)
    st.session_state.k_hl = rec["highlights"]
    st.session_state.k_viv = rec["vividness"]
    st.session_state.k_clar = rec["clarity"]
    st.session_state.k_ai = bool(ml_available() and rec.get("use_ai"))


# ----------------------------------------------------------------------
# Splash & Fullscreen Loading Overlay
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
#nx-load { position: fixed; inset: 0; z-index: 1000001; display: flex; align-items: center; justify-content: center;
  background: rgba(5,10,31,.88); backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px);
  font-family: 'Segoe UI', Arial, sans-serif; animation: nxLIn .3s ease both; }
@keyframes nxLIn { from { opacity: 0; } to { opacity: 1; } }
#nx-load .box { text-align: center; padding: 2rem 2.2rem; border-radius: 26px; max-width: 540px; width: 90%;
  border: 2px solid transparent;
  background: linear-gradient(145deg, #0f1c4d, #08112e) padding-box,
              linear-gradient(120deg, #38bdf8, #6a8bff, #a78bfa, #38bdf8) border-box;
  background-size: 100% 100%, 300% 100%; animation: nxLBorder 5s linear infinite;
  box-shadow: 0 0 70px rgba(56,130,255,.4); }
@keyframes nxLBorder { to { background-position: 0 0, -300% 0; } }
#nx-load .spin { position: relative; width: 138px; height: 138px; margin: 0 auto 1.2rem auto; display: flex; align-items: center; justify-content: center; }
#nx-load .r { position: absolute; inset: 0; border-radius: 50%; border: 5px solid transparent;
  border-top-color: #38bdf8; border-right-color: #6a8bff; animation: nxLSpin 1.1s linear infinite; }
#nx-load .r2 { inset: 12px; border-width: 4px; border-top-color: transparent; border-right-color: transparent;
  border-left-color: #a78bfa; border-bottom-color: #38bdf8; animation-duration: 1.8s; animation-direction: reverse; }
#nx-load .r3 { inset: -8px; border-width: 2px; border-top-color: rgba(56,189,248,.35); border-right-color: transparent; animation-duration: 2.6s; }
@keyframes nxLSpin { to { transform: rotate(360deg); } }
#nx-load img { width: 78px; height: 78px; border-radius: 18px; box-shadow: 0 0 28px rgba(56,130,255,.8); animation: nxLPulse 1.6s ease-in-out infinite; }
@keyframes nxLPulse { 0%,100% { transform: scale(1); } 50% { transform: scale(1.09); } }
#nx-load h2 { margin: 0; color: #fff; font-size: clamp(1.2rem, 3.2vw, 1.5rem); font-weight: 800; }
#nx-load p { margin: .45rem 0 0 0; color: #b8cdf5; font-size: .98rem; }
#nx-load .msgs { position: relative; height: 26px; margin-top: 1rem; }
#nx-load .msgs span { position: absolute; left: 0; right: 0; color: #7fd4ff; font-weight: 600; letter-spacing: .02em; font-size: .92rem; opacity: 0;
  animation: nxLMsg 10s infinite; }
@keyframes nxLMsg { 0% { opacity: 0; transform: translateY(8px); } 4%,18% { opacity: 1; transform: translateY(0); } 22%,100% { opacity: 0; transform: translateY(-6px); } }
#nx-load .bar { height: 6px; border-radius: 99px; margin-top: 1.2rem; background: rgba(255,255,255,.12); overflow: hidden; }
#nx-load .bar span { display: block; height: 100%; width: 40%; border-radius: 99px;
  background: linear-gradient(90deg, #38bdf8, #6a8bff, #a78bfa); animation: nxLBar 1.4s ease-in-out infinite; }
@keyframes nxLBar { 0% { margin-left: -40%; } 100% { margin-left: 100%; } }
#nx-load small { display: block; margin-top: .9rem; color: #7f97c8; font-size: .82rem; }
</style>
<div id="nx-load"><div class="box">
  <div class="spin"><div class="r r3"></div><div class="r"></div><div class="r r2"></div>__LOGO__</div>
  <h2>Please wait, NEXORA is working on it</h2>
  <p>__SUBTITLE__</p>
  <div class="msgs">
    <span style="animation-delay:0s">🔍 Studying sharpness and fine details</span>
    <span style="animation-delay:2.0s">🔇 Cleaning noise and compression</span>
    <span style="animation-delay:4.0s">🙂 Keeping the real face natural and bright</span>
    <span style="animation-delay:6.0s">📐 Building your high-clarity result</span>
    <span style="animation-delay:8.0s">✨ Polishing highlights and colors</span>
  </div>
  <div class="bar"><span></span></div>
  <small>Please do not close this page while processing.</small>
</div></div>
"""


def loading_html(subtitle="Enhancing every detail of your photo..."):
    logo = ""
    if logo_img is not None:
        small = logo_img.copy()
        small.thumbnail((200, 200), Image.LANCZOS)
        logo = f'<img src="{to_data_uri(small)}">'
    return LOADING_TEMPLATE.replace("__LOGO__", logo).replace("__SUBTITLE__", subtitle)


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
        '<div class="nx-badges"><span>Fast OpenCV Mode</span><span>Real-ESRGAN AI</span>'
        '<span>NAFNet Deblur</span><span>Pro Studio & BG AI</span></div>'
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
    return (
        '<div class="nx-card"><div class="nx-top">'
        f'<div class="nx-score" style="background:{ring}"><div class="nx-score-in"><b>{score}</b><small>/ 100</small></div></div>'
        '<div><h3>🔬 AI Smart Image Analysis</h3>'
        '<span style="color:#9db4de;font-size:.86rem">Measured metrics & recommended operations</span></div></div>'
        f'<div style="margin-top:.7rem">{chips}</div>'
        f'<ul class="nx-sug">{sug}</ul></div>'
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

    def cls(score):
        return "good" if score >= 75 else ("warn" if score >= 50 else "bad")

    return (
        '<div class="nx-card"><h3>📈 Measured Quality Comparison</h3>'
        f'<div class="nx-row"><span>Overall quality score</span>'
        f'<span><span class="nx-{cls(before["score"])}">{before["score"]}</span> &nbsp;➜&nbsp; '
        f'<span class="nx-{cls(after["score"])}">{after["score"]}</span>'
        f' &nbsp;<small style="color:#8fd9ff">({gain_txt})</small></span></div>{rows}</div>'
    )


def stats_html(res):
    b, a = res["before"], res["after"]
    meta = res.get("ai_meta") or {}
    if meta:
        parts = ["Real-ESRGAN"]
        if meta.get("deblur_used"):
            parts.insert(0, "NAFNet")
        if meta.get("faces_restored", 0) > 0:
            parts.append(f"GFPGAN ({meta['faces_restored']})")
        engine = " + ".join(parts)
    elif res["report"]["ai_used"]:
        engine = "AI Engine"
    else:
        engine = "NEXORA Fast Engine"
    return (
        '<div class="nx-stats">'
        f'<div class="nx-stat"><small>Original</small><b>{b.width} × {b.height}</b></div>'
        f'<div class="nx-stat"><small>Enhanced</small><b>{a.width} × {a.height}</b></div>'
        f'<div class="nx-stat"><small>Time</small><b>{res["secs"]:.1f}s</b></div>'
        f'<div class="nx-stat"><small>Engine</small><b>{engine}</b></div></div>'
    )


def empty_state_html():
    return (
        '<div class="nx-steps">'
        '<div class="nx-step"><div class="n">📤</div><b>1. Upload</b><br><small>Supports PNG, JPG, JPEG and WEBP photos.</small></div>'
        '<div class="nx-step"><div class="n">🔬</div><b>2. Smart Analysis</b><br><small>Measures sharpness, noise, compression, brightness & faces.</small></div>'
        '<div class="nx-step"><div class="n">🚀</div><b>3. Fast or AI Restore</b><br><small>Use Fast mode for instant polish, or Ultra HD / Pro AI + GFPGAN for blurry photos.</small></div>'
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
    a = after.copy()
    a.thumbnail((1600, 1600), Image.LANCZOS)
    b = before.copy()
    b.thumbnail((1600, 1600), Image.LANCZOS)
    if b.size != a.size:
        b = b.resize(a.size, Image.LANCZOS)

    max_w = int(min(1100, max(420, 740.0 * aw / max(1, ah))))
    html = (
        VIEWER_TEMPLATE
        .replace("__AFTER__", to_data_uri(a, "JPEG", 90))
        .replace("__BEFORE__", to_data_uri(b, "JPEG", 88))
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
# Left Sidebar: Account, Modes, AI Engines & Optional Portrait GFPGAN
# ----------------------------------------------------------------------
with st.sidebar:
    if logo_img is not None:
        st.image(logo_img, width=130)

    theme.sidebar_panel()
    auth.account_activity_panel()

    st.header("⚙️ Enhance Settings")
    st.selectbox("Enhancement mode", list(config.MODES.keys()), key="k_mode")
    st.caption(config.MODES[st.session_state.k_mode])

    is_fast_mode = st.session_state.k_mode == "Fast Enhancement"
    if is_fast_mode:
        st.info("Fast mode uses lightweight OpenCV only (no heavy AI models loaded).")

    st.slider("Strength", 0, 100, key="k_strength")
    st.selectbox(
        "Output resolution",
        config.SIZE_OPTIONS,
        key="k_size",
        help="2x Upscaling is fast on laptops & mobile; 4K Export outputs up to 3840px.",
    )
    st.toggle(
        "Face care (natural skin & identity)",
        key="k_face",
        disabled=is_fast_mode,
    )
    st.slider(
        "Face light & whiteness",
        0,
        100,
        key="k_face_light",
        disabled=is_fast_mode or (not st.session_state.k_face),
        help="Brightens faces and softens harsh facial contrast after enhancement.",
    )
    st.toggle(
        "Portrait background depth (bokeh)",
        key="k_bg_bokeh",
        disabled=is_fast_mode or (not segmentation_engine.seg_available()),
        help="Keeps the person sharp and adds soft portrait background separation like Remini.",
    )

    st.markdown("**🤖 AI Ultra Restore (Real-ESRGAN & Deblur)**")
    ai_info = ai_status(st.session_state.get("k_ai_model"))
    AI_READY = ai_info.get("available", False)

    if AI_READY:
        st.success(f"Real-ESRGAN Ready ({ai_info.get('device', 'CPU')})")
        if ai_info.get("note"):
            st.caption(ai_info["note"])
    else:
        st.error("AI engine unavailable")
        st.caption(str(ai_info.get("error", "Unknown AI error")))

    st.toggle(
        "Enable Real-ESRGAN AI",
        key="k_ai",
        disabled=(not AI_READY) or is_fast_mode,
        help="Auto-used in Ultra HD & Pro AI Restoration; optional in HD/Smart/Portrait.",
    )
    st.selectbox(
        "AI model",
        list(AI_MODELS.keys()),
        key="k_ai_model",
        disabled=(not AI_READY) or is_fast_mode,
    )

    st.toggle(
        "AI Deblurring (NAFNet)",
        key="k_deblur",
        disabled=(not AI_READY) or is_fast_mode,
        help="Auto-used in Professional AI Restoration when downloaded.",
    )
    if (st.session_state.k_deblur or st.session_state.k_mode == "Professional AI Restoration") and AI_READY and not is_fast_mode and not deblur_ready():
        st.warning("NAFNet model (~92 MB) is not downloaded yet.")
        if st.button("⬇️ Download NAFNet (~92 MB)", key="sb_dl_deblur", use_container_width=True):
            with st.spinner("Downloading NAFNet ONNX model..."):
                try:
                    download_deblur_model()
                    st.rerun()
                except Exception as exc:
                    st.error(f"Download failed: {exc}")

    # Preserved Left Sidebar Section: Optional Portrait GFPGAN (off by default)
    st.markdown("**🙂 Optional Portrait GFPGAN**")
    st.toggle(
        "Optional Portrait GFPGAN",
        key="k_gfpgan",
        disabled=(not AI_READY) or is_fast_mode,
        help="Disabled by default. Restores sharp eyes/hair on blurry portraits while keeping real identity.",
    )
    st.slider(
        "GFPGAN Restoration Strength",
        20,
        90,
        key="k_gfpgan_strength",
        disabled=is_fast_mode or (not st.session_state.k_gfpgan),
        help="Higher values recover sharper eyes & hair on very blurry faces (recommended: 65–78).",
    )
    if st.session_state.k_gfpgan and AI_READY and not is_fast_mode and not gfpgan_ready():
        st.error("GFPGAN model (GFPGANv1.4.onnx, ~340 MB) is not downloaded yet.")
        if st.button("⬇️ Download GFPGAN (~340 MB)", key="sb_dl_gfp", use_container_width=True):
            with st.spinner("Downloading GFPGANv1.4.onnx..."):
                try:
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
loading_slot = st.empty()
progress_slot = st.empty()

tab_enhance, tab_studio, tab_about, tab_history = st.tabs(
    ["✨ Enhance", "🎨 Pro Studio", "ℹ️ About", "🕘 History"]
)


# ----------------------------------------------------------------------
# TAB 1 - Enhance (Strict Mode-Gated AI + NEXORA Loading Page + Progress)
# ----------------------------------------------------------------------
def run_enhancement(original, info, eff_scale, name):
    ss = st.session_state
    mode = ss.k_mode
    is_fast = mode == "Fast Enhancement"
    is_ultra = mode == "Ultra HD Enhancement"
    is_pro_ai = mode == "Professional AI Restoration"

    use_ai = (not is_fast) and ml_available() and (ss.k_ai or is_ultra or is_pro_ai)
    use_deblur = use_ai and (ss.k_deblur or is_pro_ai) and deblur_ready()
    use_gfp = (not is_fast) and ss.k_gfpgan and gfpgan_ready()

    subtitle = (
        f"Running {mode} with AI restoration..."
        if (use_ai or use_gfp)
        else f"Applying {mode} (fast optimization)..."
    )
    loading_slot.markdown(loading_html(subtitle), unsafe_allow_html=True)
    pbar = progress_slot.progress(0.05, text="Preparing image...")

    ai_meta_box = {}
    warnings_list = []

    if (ss.k_deblur or is_pro_ai) and (not is_fast) and (not deblur_ready()):
        warnings_list.append("NAFNet deblur model (~92 MB) is not downloaded yet; click 'Download NAFNet' in the sidebar for stronger blur removal.")
    if ss.k_gfpgan and (not is_fast) and (not gfpgan_ready()):
        warnings_list.append("GFPGAN model (~340 MB) is not downloaded yet; click 'Download GFPGAN' in the sidebar for Remini-style blurry face clarity.")

    try:
        upscaler = None
        if use_ai:
            model = ss.k_ai_model
            gfp_str = float(ss.k_gfpgan_strength) / 100.0

            def _on_ai_progress(frac, done, total):
                pct = min(0.88, 0.12 + 0.76 * float(frac))
                label = "Running NAFNet + Real-ESRGAN AI" if use_deblur else "Running Real-ESRGAN AI"
                pbar.progress(pct, text=f"{label} (step {done}/{total})...")

            def _run_ml(bgr, sc):
                out_bgr, meta = ml_upscale_detailed(
                    bgr,
                    sc,
                    model_name=model,
                    face_restore=use_gfp,
                    face_strength=gfp_str,
                    deblur=use_deblur,
                    progress=_on_ai_progress,
                )
                ai_meta_box["meta"] = meta
                return out_bgr

            upscaler = _run_ml
        elif use_gfp:
            gfp_str = float(ss.k_gfpgan_strength) / 100.0
            from ml_engine import _restore_faces_gfpgan

            def _run_gfp_only(bgr, sc):
                out_bgr, n_faces = _restore_faces_gfpgan(bgr, blend_strength=gfp_str)
                ai_meta_box["meta"] = {
                    "model_file": "GFPGANv1.4.onnx",
                    "deblur_used": False,
                    "faces_restored": n_faces,
                }
                return out_bgr

            upscaler = _run_gfp_only

        if not use_ai and not use_gfp:
            pbar.progress(0.35, text=f"Applying {mode} (fast OpenCV engine)...")

        t0 = time.time()
        enhanced, report = enhance_image(
            original,
            mode=mode,
            strength=ss.k_strength,
            scale=eff_scale,
            face_fix=ss.k_face and (not is_fast),
            highlights=ss.k_hl,
            vividness=ss.k_viv,
            clarity=ss.k_clar,
            face_glow=info["recommended"].get("face_glow", 40) if (ss.k_face and not is_fast) else 0,
            face_light=ss.k_face_light if (ss.k_face and not is_fast) else 0,
            info=info,
            upscaler=upscaler,
        )

        # Optional Portrait Background Depth Bokeh (like Reference Image 1)
        if (not is_fast) and ss.k_bg_bokeh and segmentation_engine.seg_available():
            try:
                pbar.progress(0.90, text="Applying soft portrait background depth...")
                enh_arr = np.array(enhanced)
                mask = segmentation_engine.predict_subject_mask(enh_arr, edge_feather=3)
                bokeh_arr = segmentation_engine.apply_background_blur(enh_arr, mask, blur_intensity=14)
                enhanced = Image.fromarray(bokeh_arr)
            except Exception as seg_exc:
                warnings_list.append(f"Background depth skipped: {seg_exc}")

        meta = ai_meta_box.get("meta")
        if meta and use_gfp and meta.get("faces_restored", 0) == 0:
            warnings_list.append("GFPGAN ran, but no clear frontal face was detected in this framing.")
        if report.get("ai_error"):
            warnings_list.append(report["ai_error"])

        pbar.progress(0.94, text="Computing quality metrics & saving...")
        after_info = analyze_image(enhanced)
        save_result(name, original, enhanced, mode, eff_scale)
        viewer_html, viewer_h = build_viewer(original, enhanced)
        png_bytes = image_to_bytes(enhanced, "PNG")
        jpg_bytes = image_to_bytes(enhanced, "JPEG")
        pbar.progress(1.0, text="Done!")

        ss.result = {
            "before": original,
            "after": enhanced,
            "report": report,
            "ai_meta": meta,
            "warnings": warnings_list,
            "secs": time.time() - t0,
            "name": name,
            "info": info,
            "after_info": after_info,
            "viewer_html": viewer_html,
            "viewer_h": viewer_h,
            "png": png_bytes,
            "jpg": jpg_bytes,
        }
        gc.collect()
        return True, None
    except Exception as exc:
        return False, str(exc)
    finally:
        loading_slot.empty()
        progress_slot.empty()


with tab_enhance:
    uploaded = st.file_uploader(
        "Upload a photo (PNG, JPG, JPEG, WEBP)",
        type=None,
        key="enh_upload",
    )

    if uploaded is None:
        st.session_state.result = None
        st.session_state.source_key = None
        st.session_state.analysis = None
        st.markdown(empty_state_html(), unsafe_allow_html=True)
    elif uploaded.size > config.MAX_UPLOAD_MB * 1024 * 1024:
        st.error(f"File exceeds {config.MAX_UPLOAD_MB} MB limit.")
    else:
        key = f"{uploaded.name}-{uploaded.size}"
        if st.session_state.source_key != key:
            st.session_state.source_key = key
            st.session_state.result = None
            st.session_state.analysis = None

        try:
            original = load_image(uploaded)
        except Exception as exc:
            st.error(f"Could not read this image: {exc}")
            original = None

        if original is not None:
            w, h = original.size
            if st.session_state.analysis is None:
                with st.spinner("Running AI Smart Image Analysis..."):
                    st.session_state.analysis = analyze_image(original)
            info = st.session_state.analysis

            eff_scale = target_scale(st.session_state.k_size, w, h)
            out_w, out_h = int(round(w * eff_scale)), int(round(h * eff_scale))

            if st.session_state.result is None:
                c1, c2 = st.columns([1, 1.1], gap="large")
                with c1:
                    st.image(original, caption=f"Original Photo • {w} × {h}px", use_container_width=True)
                with c2:
                    st.markdown(analysis_card_html(info), unsafe_allow_html=True)
                    if info.get("blurry") and info.get("portrait") and not st.session_state.k_gfpgan:
                        st.info("💡 Tip: Blurry portrait detected—for Remini-style face clarity, enable **Optional Portrait GFPGAN** in the left sidebar.")
                    st.caption(f"Target output: **{out_w} × {out_h}px** • Mode: **{st.session_state.k_mode}**")
                    b1, b2 = st.columns(2)
                    with b1:
                        st.button("🎯 Use recommended settings", on_click=apply_recommended, use_container_width=True)
                    with b2:
                        go = st.button("✨ Enhance Image", type="primary", use_container_width=True)

                if go:
                    ok, err = run_enhancement(original, info, eff_scale, uploaded.name)
                    if ok:
                        st.rerun()
                    else:
                        st.error(f"Enhancement failed: {err}")

            res = st.session_state.result
            if res is not None:
                st.markdown(
                    '<div class="nx-card"><div class="nx-ok"><span class="big">✅</span><div>'
                    '<h3 style="margin:0">Enhancement complete</h3>'
                    f'<span style="color:#9db4de">Enhanced to {res["after"].width} × {res["after"].height}px in '
                    f'{res["secs"]:.1f}s. Drag the slider or zoom up to 400% to compare.</span>'
                    '</div></div></div>',
                    unsafe_allow_html=True,
                )
                for w_msg in res.get("warnings") or []:
                    st.warning(w_msg)

                components.html(res["viewer_html"], height=res["viewer_h"])
                st.markdown(stats_html(res), unsafe_allow_html=True)

                d1, d2 = st.columns(2)
                stem = Path(res["name"]).stem
                with d1:
                    st.download_button(
                        "⬇️ Download Full-Res PNG",
                        data=res["png"],
                        file_name=f"{stem}_nexora.png",
                        mime="image/png",
                        type="primary",
                        use_container_width=True,
                    )
                with d2:
                    st.download_button(
                        "⬇️ Download JPEG (High Quality)",
                        data=res["jpg"],
                        file_name=f"{stem}_nexora.jpg",
                        mime="image/jpeg",
                        use_container_width=True,
                    )

                st.markdown(result_summary_html(res), unsafe_allow_html=True)

                if st.button("🔄 Try other settings", use_container_width=False):
                    st.session_state.result = None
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
                <li>AI-based image enhancement uses pretrained models such as Real-ESRGAN, NAFNet, GFPGAN (optional), and U2-Net.</li>
                <li>Visual Studio Code is used for development.</li>
                <li>GitHub is used for source-code management.</li>
                <li>Streamlit Community Cloud is used for hosting.</li>
                <li>The web application has also been converted into an Android application.</li>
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
                <li>Choose Fast/HD mode or Ultra HD / Pro AI Restoration.</li>
                <li>Adjust manual tools, Background Blur, Background Remover, or AI Ultra Restore.</li>
                <li>Preview the result.</li>
                <li>Compare original and enhanced images up to 400%.</li>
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
          <div class="nx-tech"><b>👁️ OpenCV & NumPy</b><small>Fast enhancement, sharpness, blur, denoising, face detection, and image analysis.</small></div>
          <div class="nx-tech"><b>🖼️ Pillow (PIL)</b><small>EXIF orientation handling, transparent RGBA PNG support, and high-res export.</small></div>
          <div class="nx-tech"><b>🤖 ONNX Runtime AI</b><small>Real-ESRGAN super-resolution, NAFNet deblurring, U2-Net segmentation, and optional GFPGAN.</small></div>
          <div class="nx-tech"><b>🗄️ SQLite & bcrypt</b><small>Secure password hashing, Remember Me token sessions, login history, and 48h cleanup.</small></div>
        </div>
        """,
        unsafe_allow_html=True,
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
                    st.image(history_thumb(str(target_path), target_path.stat().st_mtime), use_container_width=True)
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
                            data=enhanced_path.read_bytes(),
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