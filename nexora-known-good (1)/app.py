"""
NEXORA Smart Image Lab - app.py
Upload -> automatic analysis -> enhance (up to 4K) -> zoom/compare -> download -> history
Run with:  python -m streamlit run app.py
"""
import io
import time
import uuid
import base64
from datetime import datetime
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageDraw, ImageFont, ImageOps

import config
import auth
import database
import edit_studio
import theme
from enhancement_engine import enhance_image, analyze_image

# Real AI engine: Real-ESRGAN ONNX
try:
    from ml_engine import (
        ml_available,
        ml_upscale,
        MODELS as AI_MODELS,
        DEFAULT_MODEL,
        ai_status,
    )
    AI_IMPORT_ERROR = None

except Exception as e:
    AI_IMPORT_ERROR = str(e)
    AI_MODELS = {"Balanced (Real-ESRGAN)": {}}
    DEFAULT_MODEL = "Balanced (Real-ESRGAN)"

    def ml_available():
        return False

    def ml_upscale(bgr, scale, model_name=None):
        raise RuntimeError(
            f"AI module could not load: {AI_IMPORT_ERROR}"
        )

    def ai_status():
        return {
            "available": False,
            "error": AI_IMPORT_ERROR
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
    """Draw the NEXORA logo with code (512 x 512)."""
    S = 512
    img = Image.new("RGB", (S, S), (6, 12, 34))
    d = ImageDraw.Draw(img)

    # glowing blue border + navy body
    d.rounded_rectangle((14, 14, 498, 498), radius=90, fill=(56, 120, 255))
    d.rounded_rectangle((24, 24, 488, 488), radius=82, fill=(11, 20, 55))

    # photo frame
    fx0, fy0, fx1, fy1 = 130, 80, 382, 300
    d.rounded_rectangle((fx0 - 8, fy0 - 8, fx1 + 8, fy1 + 8), radius=22, fill=(96, 165, 250))
    d.rectangle((fx0, fy0, fx1, fy1), fill=(0, 0, 0))
    mid = (fx0 + fx1) // 2

    # before (left half): dull
    d.rectangle((fx0, fy0, mid, fy1), fill=(150, 165, 185))
    d.polygon([(fx0, 230), (180, 160), (225, 205), (255, 175), (mid, 215),
               (mid, fy1), (fx0, fy1)], fill=(105, 118, 132))
    d.polygon([(fx0, 262), (mid, 250), (mid, fy1), (fx0, fy1)], fill=(88, 100, 112))

    # after (right half): vivid
    d.rectangle((mid, fy0, fx1, fy1), fill=(40, 130, 235))
    d.polygon([(mid, 215), (300, 130), (345, 195), (365, 175), (fx1, 205),
               (fx1, fy1), (mid, fy1)], fill=(70, 120, 90))
    d.polygon([(285, 150), (300, 130), (318, 160), (302, 152)], fill=(245, 250, 255))
    d.polygon([(mid, 255), (fx1, 245), (fx1, fy1), (mid, fy1)], fill=(24, 110, 60))
    d.ellipse((330, 100, 372, 130), fill=(235, 245, 255))

    # divider line
    d.line((mid, fy0, mid, fy1), fill=(255, 255, 255), width=4)

    # sparkles
    def star(cx, cy, r):
        k = r * 0.28
        d.polygon([(cx, cy - r), (cx + k, cy - k), (cx + r, cy), (cx + k, cy + k),
                   (cx, cy + r), (cx - k, cy + k), (cx - r, cy), (cx - k, cy - k)],
                  fill=(255, 255, 255))
    star(392, 70, 26)
    star(425, 120, 15)

    # AI chip badge
    cx, cy, r = 372, 268, 46
    d.ellipse((cx - r - 5, cy - r - 5, cx + r + 5, cy + r + 5), fill=(80, 130, 255))
    d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(11, 20, 55))
    d.rounded_rectangle((cx - 26, cy - 26, cx + 26, cy + 26), radius=6,
                        outline=(120, 190, 255), width=3)
    for off in (-14, 0, 14):
        d.line((cx + off, cy - 36, cx + off, cy - 26), fill=(120, 190, 255), width=3)
        d.line((cx + off, cy + 26, cx + off, cy + 36), fill=(120, 190, 255), width=3)
        d.line((cx - 36, cy + off, cx - 26, cy + off), fill=(120, 190, 255), width=3)
        d.line((cx + 26, cy + off, cx + 36, cy + off), fill=(120, 190, 255), width=3)
    f_ai = _font(30)
    bb = d.textbbox((0, 0), "AI", font=f_ai)
    d.text((cx - (bb[2] - bb[0]) / 2 - bb[0], cy - (bb[3] - bb[1]) / 2 - bb[1]),
           "AI", font=f_ai, fill=(255, 255, 255))

    # swoosh ring (left)
    d.arc((60, 150, 200, 330), start=110, end=250, fill=(80, 150, 255), width=8)

    # NEXORA title (X in blue)
    f_title = _font(78)
    parts = [("NE", (255, 255, 255)), ("X", (70, 160, 255)), ("ORA", (255, 255, 255))]
    widths = [d.textlength(t, font=f_title) for t, _ in parts]
    x = (S - sum(widths)) / 2
    for (t, col), w in zip(parts, widths):
        d.text((x, 332), t, font=f_title, fill=col)
        x += w

    # subtitle with side lines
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
# Page setup
# ----------------------------------------------------------------------
st.set_page_config(
    page_title=config.APP_NAME,
    page_icon=logo_img if logo_img is not None else "✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_CSS = """
<style>
[data-testid="stAppViewContainer"] {
  background-image: radial-gradient(900px 480px at 8% -8%, rgba(37,99,235,.16), transparent 60%),
                    radial-gradient(800px 460px at 100% 0%, rgba(124,58,237,.12), transparent 55%);
}
.block-container { padding-top: 2.2rem; max-width: 1250px; }
footer { visibility: hidden; }

/* ---------- animated gradient-border cards ---------- */
.nx-card {
  position: relative; border-radius: 18px; padding: 1.1rem 1.3rem; color: #e8eefc;
  border: 2px solid transparent; margin-bottom: 1rem;
  background: linear-gradient(#0d1633, #0d1633) padding-box,
              linear-gradient(120deg, #38bdf8, #6a8bff, #a78bfa, #38bdf8) border-box;
  background-size: 100% 100%, 300% 100%;
  animation: nxBorder 7s linear infinite;
  box-shadow: 0 10px 34px rgba(8,20,70,.40), 0 0 40px rgba(56,130,255,.10);
}
@keyframes nxBorder { to { background-position: 0 0, -300% 0; } }
.nx-card h3 { margin: 0 0 .5rem 0; color: #fff; font-size: 1.15rem; }

/* ---------- hero ---------- */
.nx-hero { display: flex; align-items: center; gap: 1.4rem; flex-wrap: wrap; padding: 1.4rem 1.6rem;
  background: linear-gradient(135deg, #0b1437, #14307f) padding-box,
              linear-gradient(120deg, #38bdf8, #6a8bff, #a78bfa, #38bdf8) border-box; background-size: 100% 100%, 300% 100%; }
.nx-hero-logo { width: 104px; height: 104px; border-radius: 24px; box-shadow: 0 0 30px rgba(56,130,255,.65); }
.nx-hero h1 { margin: 0; font-size: 2.3rem; color: #fff; line-height: 1.1; }
.nx-hero p { margin: .35rem 0 .7rem 0; color: #bcd0f5; font-size: 1.02rem; }
.nx-badges span { display: inline-block; margin: 0 8px 6px 0; padding: 3px 12px; border-radius: 999px;
  background: rgba(120,170,255,.16); border: 1px solid rgba(120,170,255,.4); color: #dbe7ff; font-size: .8rem; font-weight: 600; }

/* ---------- analysis ---------- */
.nx-top { display: flex; align-items: center; gap: 1rem; }
.nx-score { width: 92px; height: 92px; border-radius: 50%; display: flex; align-items: center; justify-content: center; flex: none; }
.nx-score-in { width: 72px; height: 72px; border-radius: 50%; background: #0d1633; display: flex; flex-direction: column;
  align-items: center; justify-content: center; line-height: 1; }
.nx-score-in b { font-size: 1.7rem; color: #fff; } .nx-score-in small { color: #8aa3d6; font-size: .7rem; margin-top: 2px; }
.nx-chip { display: inline-block; margin: 4px 6px 0 0; padding: 3px 11px; border-radius: 999px; font-size: .78rem;
  background: rgba(255,255,255,.06); border: 1px solid rgba(255,255,255,.14); color: #cfdcf7; }
.nx-chip i { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 6px; background: #22c55e; }
.nx-chip.warn i { background: #f59e0b; } .nx-chip.bad i { background: #ef4444; } .nx-chip b { color: #fff; }
.nx-sug { list-style: none; margin: .8rem 0 0 0; padding: 0; }
.nx-sug li { display: flex; gap: 10px; align-items: flex-start; padding: 7px 0; border-top: 1px solid rgba(255,255,255,.08); }
.nx-ico { font-size: 1.25rem; width: 30px; text-align: center; }
.nx-sug small { color: #9db4de; }

/* ---------- result ---------- */
.nx-stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 1rem 0; }
.nx-stat { padding: .8rem 1rem; border-radius: 14px; color: #e8eefc; text-align: center;
  background: linear-gradient(145deg, #112050, #0b1433); border: 1px solid rgba(110,160,255,.4); }
.nx-stat small { display: block; color: #8fa8dc; font-size: .75rem; letter-spacing: .06em; text-transform: uppercase; }
.nx-stat b { font-size: 1.25rem; color: #fff; }
.nx-row { display: flex; justify-content: space-between; align-items: center; padding: 7px 0; border-top: 1px solid rgba(255,255,255,.08); color: #cfdcf7; }
.nx-row:first-of-type { border-top: none; }
.nx-good { color: #4ade80; font-weight: 700; } .nx-warn { color: #fbbf24; font-weight: 700; } .nx-bad { color: #f87171; font-weight: 700; }
.nx-ok { display: flex; align-items: center; gap: 12px; }
.nx-ok .big { font-size: 1.8rem; }

/* ---------- empty state ---------- */
.nx-steps { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin: 1rem 0; }
.nx-step { padding: 1rem; border-radius: 16px; color: #e8eefc; background: linear-gradient(145deg, #112050, #0b1433);
  border: 1px solid rgba(110,160,255,.4); }
.nx-step .n { font-size: 1.6rem; } .nx-step b { color: #fff; } .nx-step small { color: #9db4de; }

/* ---------- Streamlit widgets ---------- */
section[data-testid="stFileUploaderDropzone"], div[data-testid="stFileUploaderDropzone"] {
  border: 2px dashed #4f8cff; border-radius: 18px; background: rgba(56,130,255,.08); padding: 1.4rem; }
div[data-testid="stImage"] img { border-radius: 16px; border: 2px solid rgba(96,165,250,.6);
  box-shadow: 0 10px 30px rgba(0,0,0,.35), 0 0 24px rgba(56,130,255,.18); }
div.stButton > button, div.stDownloadButton > button { border-radius: 12px; font-weight: 600; padding: .55rem 1.2rem;
  border: 1px solid rgba(110,160,255,.55); transition: all .2s ease; }
div.stButton > button:hover, div.stDownloadButton > button:hover { transform: translateY(-2px);
  box-shadow: 0 6px 22px rgba(56,130,255,.45); border-color: #7db2ff; }
div.stButton > button[kind="primary"], div.stDownloadButton > button[kind="primary"] {
  background: linear-gradient(135deg, #1d4ed8, #38bdf8); border: none; color: #fff; font-size: 1.05rem; padding: .7rem 1.4rem;
  box-shadow: 0 6px 22px rgba(56,130,255,.4); }
button[data-baseweb="tab"] { font-weight: 600; font-size: 1.02rem; }
div[data-baseweb="tab-highlight"] { background: linear-gradient(90deg, #38bdf8, #a78bfa); height: 3px; }
section[data-testid="stSidebar"] { border-right: 1px solid rgba(110,160,255,.35); }
div[data-testid="stExpander"] { border: 1px solid rgba(110,160,255,.35); border-radius: 14px; }
.hist-card { border: 1px solid rgba(110,160,255,.4); border-radius: 14px; padding: .6rem; margin-bottom: .8rem; }
@media (max-width: 800px) { .nx-stats { grid-template-columns: repeat(2, 1fr); } .nx-steps { grid-template-columns: 1fr; } }
</style>
"""
st.markdown(APP_CSS, unsafe_allow_html=True)

# Make sure folders exist and old images are cleaned up (once per session)
config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if "initialized" not in st.session_state:
    database.init_db()
    database.cleanup_expired()
    st.session_state.initialized = True
    st.session_state.result = None
    st.session_state.source_key = None
    st.session_state.analysis = None

# default values of the sidebar controls
DEFAULTS = {
    "k_mode": config.SMART_MODE, "k_strength": 60, "k_size": "4K Ultra HD",
    "k_face": True, "k_glow": 45, "k_hl": 50, "k_viv": 50, "k_clar": 60,
    "k_ai": False, "k_ai_model": DEFAULT_MODEL,
}
for _k, _v in DEFAULTS.items():
    st.session_state.setdefault(_k, _v)


# ----------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------
def load_image(file) -> Image.Image:
    """Open an uploaded file, fix rotation, convert to RGB, limit size."""
    img = Image.open(file)
    img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail((config.MAX_INPUT_SIDE, config.MAX_INPUT_SIDE), Image.LANCZOS)
    return img


def image_to_bytes(img: Image.Image, fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    if fmt.upper() in ("JPG", "JPEG"):
        img.convert("RGB").save(buf, "JPEG", quality=95, subsampling=0)
    else:
        img.save(buf, "PNG", compress_level=3)
    return buf.getvalue()


def to_data_uri(img: Image.Image, quality: int = 88) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def target_scale(size_label, w, h):
    """How much to enlarge, based on the sidebar choice (never above the safe limit)."""
    if size_label == "2x bigger":
        s = 2.0
    elif size_label == "4x bigger":
        s = 4.0
    elif size_label == "4K Ultra HD":
        s = config.UHD_SIDE / float(max(w, h))
    else:
        s = 1.0
    return max(1.0, min(s, config.MAX_OUTPUT_SIDE / float(max(w, h))))


def save_result(name, before, after, mode, scale):
    """Save images to disk + record in database (auto-deleted after 48 hours)."""
    rid = uuid.uuid4().hex[:10]
    original_path = config.UPLOAD_DIR / f"{rid}_original.jpg"
    enhanced_path = config.OUTPUT_DIR / f"{rid}_enhanced.jpg"
    before.save(original_path, "JPEG", quality=92)
    after.save(enhanced_path, "JPEG", quality=95, subsampling=0)
    database.add_record(name, mode, int(round(scale)), str(original_path), str(enhanced_path), owner=auth.current_owner())


@st.cache_data(show_spinner=False, max_entries=80)
def history_thumb(path_str, mtime):
    im = Image.open(path_str)
    im.draft("RGB", (700, 700))
    im = im.convert("RGB")
    im.thumbnail((640, 640), Image.LANCZOS)
    return im


def apply_recommended():
    """Button callback: copy the analysis recommendations into the sidebar controls."""
    info = st.session_state.get("analysis")
    if not info:
        return
    rec = info["recommended"]
    st.session_state.k_mode = rec["mode"]
    st.session_state.k_strength = rec["strength"]
    st.session_state.k_size = rec["size"]
    st.session_state.k_face = rec["faces"]
    st.session_state.k_glow = rec["face_glow"]
    st.session_state.k_hl = rec["highlights"]
    st.session_state.k_viv = rec["vividness"]
    st.session_state.k_clar = rec["clarity"]


def build_splash_html(logo_uri):
    """HTML + CSS for the animated welcome screen (pure CSS, no JavaScript)."""
    import random
    rnd = random.Random(7)
    dots = ""
    for _ in range(26):
        dots += (
            f'<i style="left:{rnd.randint(2, 98)}%;top:{rnd.randint(5, 95)}%;'
            f'width:{rnd.randint(3, 7)}px;height:{rnd.randint(3, 7)}px;'
            f'animation-delay:{rnd.uniform(0, 3):.2f}s;'
            f'animation-duration:{rnd.uniform(3, 6):.2f}s"></i>'
        )
    logo_tag = f'<img class="nx-logo" src="{logo_uri}">' if logo_uri else ""
    return f"""
<style>
#nx-splash {{
  position: fixed; inset: 0; z-index: 1000000;
  display: flex; flex-direction: column; align-items: center; justify-content: center;
  text-align: center; overflow: hidden; font-family: 'Segoe UI', Arial, sans-serif;
  background: radial-gradient(circle at 50% 38%, #14338a 0%, #0b1437 48%, #050a1f 100%);
  animation: nxFadeOut .9s ease 4.6s forwards;
}}
@keyframes nxFadeOut {{ to {{ opacity: 0; visibility: hidden; }} }}
#nx-splash .nx-orb {{ position: absolute; border-radius: 50%; filter: blur(70px); opacity: .55;
  animation: nxDrift 7s ease-in-out infinite alternate; }}
#nx-splash .nx-o1 {{ width: 420px; height: 420px; background: #2563eb; top: -120px; left: -100px; }}
#nx-splash .nx-o2 {{ width: 380px; height: 380px; background: #7c3aed; bottom: -140px; right: -90px; animation-delay: -2s; }}
#nx-splash .nx-o3 {{ width: 300px; height: 300px; background: #06b6d4; bottom: 10%; left: 12%; opacity: .3; animation-delay: -4s; }}
@keyframes nxDrift {{ from {{ transform: translate(0,0) scale(1); }} to {{ transform: translate(50px,-40px) scale(1.18); }} }}
#nx-splash .nx-dots i {{ position: absolute; border-radius: 50%; background: #9ec5ff; opacity: 0;
  animation: nxTwinkle 4s ease-in-out infinite; }}
@keyframes nxTwinkle {{ 0%,100% {{ opacity: 0; transform: translateY(0); }} 50% {{ opacity: .9; transform: translateY(-18px); }} }}
#nx-splash .nx-logo-wrap {{ position: relative; width: 210px; height: 210px; display: flex;
  align-items: center; justify-content: center; z-index: 2;
  animation: nxPop 1.2s cubic-bezier(.2,.9,.3,1.25) .2s both; }}
@keyframes nxPop {{ from {{ opacity: 0; transform: scale(.25) rotate(-14deg); }} to {{ opacity: 1; transform: scale(1) rotate(0); }} }}
#nx-splash .nx-logo {{ width: 150px; height: 150px; border-radius: 34px; position: relative; z-index: 2;
  box-shadow: 0 0 40px rgba(56,130,255,.75), 0 0 100px rgba(56,130,255,.4);
  animation: nxFloat 3.2s ease-in-out 1.4s infinite; }}
@keyframes nxFloat {{ 0%,100% {{ transform: translateY(0); box-shadow: 0 0 40px rgba(56,130,255,.75), 0 0 100px rgba(56,130,255,.4); }}
  50% {{ transform: translateY(-8px); box-shadow: 0 0 55px rgba(90,160,255,.95), 0 0 130px rgba(90,160,255,.55); }} }}
#nx-splash .nx-ring {{ position: absolute; inset: 0; border-radius: 50%; border: 3px solid transparent;
  border-top-color: #38bdf8; border-right-color: #6a8bff; animation: nxSpin 2.4s linear infinite; }}
#nx-splash .nx-ring2 {{ inset: 14px; border-width: 2px; border-top-color: transparent; border-left-color: #a78bfa;
  border-bottom-color: #38bdf8; animation-duration: 3.6s; animation-direction: reverse; }}
@keyframes nxSpin {{ to {{ transform: rotate(360deg); }} }}
#nx-splash .nx-welcome {{ margin-top: 26px; z-index: 2; color: #9ec5ff; font-size: 1.05rem; font-weight: 600;
  letter-spacing: .55em; padding-left: .55em; opacity: 0; animation: nxUp .9s ease 1.1s forwards; }}
#nx-splash .nx-title {{ z-index: 2; margin: 6px 0 0 0; font-weight: 800; line-height: 1.05;
  font-size: clamp(2.8rem, 9vw, 5.4rem); opacity: 0;
  background: linear-gradient(100deg, #ffffff 0%, #8ec5ff 30%, #ffffff 50%, #8ec5ff 70%, #ffffff 100%);
  background-size: 250% 100%; -webkit-background-clip: text; background-clip: text;
  -webkit-text-fill-color: transparent; color: transparent;
  animation: nxTitle 1.3s cubic-bezier(.2,.8,.2,1) 1.5s forwards, nxShine 2.6s linear 2.6s infinite; }}
@keyframes nxTitle {{ from {{ opacity: 0; letter-spacing: .7em; transform: translateY(16px); }}
  to {{ opacity: 1; letter-spacing: .14em; transform: translateY(0); }} }}
@keyframes nxShine {{ from {{ background-position: 0% 0; }} to {{ background-position: -250% 0; }} }}
#nx-splash .nx-sub {{ z-index: 2; display: flex; align-items: center; gap: 14px; margin-top: 10px; color: #cfe0ff;
  font-size: 1.05rem; font-weight: 600; letter-spacing: .38em; opacity: 0; animation: nxUp .9s ease 2.3s forwards; }}
#nx-splash .nx-sub b {{ display: block; height: 2px; width: 0; background: linear-gradient(90deg, transparent, #38bdf8);
  animation: nxLine .9s ease 2.4s forwards; }}
#nx-splash .nx-sub b:last-child {{ background: linear-gradient(270deg, transparent, #38bdf8); }}
@keyframes nxLine {{ to {{ width: 70px; }} }}
#nx-splash .nx-tag {{ z-index: 2; margin-top: 18px; color: #9db4de; font-size: .98rem; letter-spacing: .04em;
  opacity: 0; animation: nxUp .9s ease 2.9s forwards; }}
@keyframes nxUp {{ from {{ opacity: 0; transform: translateY(14px); }} to {{ opacity: 1; transform: translateY(0); }} }}
#nx-splash .nx-bar {{ position: absolute; bottom: 9%; left: 50%; transform: translateX(-50%); z-index: 2;
  width: min(300px, 60vw); height: 5px; border-radius: 99px; background: rgba(255,255,255,.14); overflow: hidden; }}
#nx-splash .nx-bar span {{ display: block; height: 100%; width: 0; border-radius: 99px;
  background: linear-gradient(90deg, #38bdf8, #6a8bff, #a78bfa); animation: nxLoad 4.1s ease-in-out .4s forwards; }}
@keyframes nxLoad {{ to {{ width: 100%; }} }}
#nx-splash .nx-load {{ position: absolute; bottom: 5.5%; left: 0; right: 0; z-index: 2; color: #7f97c8;
  font-size: .8rem; letter-spacing: .2em; opacity: 0; animation: nxUp .8s ease 1s forwards; }}
</style>
<div id="nx-splash">
  <div class="nx-orb nx-o1"></div><div class="nx-orb nx-o2"></div><div class="nx-orb nx-o3"></div>
  <div class="nx-dots">{dots}</div>
  <div class="nx-logo-wrap"><div class="nx-ring"></div><div class="nx-ring nx-ring2"></div>{logo_tag}</div>
  <div class="nx-welcome">WELCOME TO</div>
  <div class="nx-title">NEXORA</div>
  <div class="nx-sub"><b></b>SMART IMAGE LAB<b></b></div>
  <div class="nx-tag">Turn blurry, old and low-quality photos into sharp, clear images</div>
  <div class="nx-bar"><span></span></div>
  <div class="nx-load">LOADING YOUR LAB...</div>
</div>
"""


def show_splash():
    """Animated welcome screen, shown once when someone opens the app."""
    if st.session_state.get("splash_done"):
        return
    st.session_state.splash_done = True
    uri = ""
    if logo_img is not None:
        small = logo_img.copy()
        small.thumbnail((260, 260), Image.LANCZOS)
        uri = to_data_uri(small)
    st.markdown(build_splash_html(uri), unsafe_allow_html=True)




# ----------------------------------------------------------------------
# Loading screen shown while NEXORA enhances the photo
# ----------------------------------------------------------------------
LOADING_TEMPLATE = """
<style>
#nx-load { position: fixed; inset: 0; z-index: 1000001; display: flex; align-items: center; justify-content: center;
  background: rgba(5,10,31,.88); backdrop-filter: blur(8px); -webkit-backdrop-filter: blur(8px);
  font-family: 'Segoe UI', Arial, sans-serif; animation: nxLIn .35s ease both; }
@keyframes nxLIn { from { opacity: 0; } to { opacity: 1; } }
#nx-load .box { text-align: center; padding: 2.2rem 2.6rem; border-radius: 26px; max-width: 560px; width: 88%;
  border: 2px solid transparent;
  background: linear-gradient(145deg, #0f1c4d, #08112e) padding-box,
              linear-gradient(120deg, #38bdf8, #6a8bff, #a78bfa, #38bdf8) border-box;
  background-size: 100% 100%, 300% 100%; animation: nxLBorder 5s linear infinite;
  box-shadow: 0 0 70px rgba(56,130,255,.4); }
@keyframes nxLBorder { to { background-position: 0 0, -300% 0; } }
#nx-load .spin { position: relative; width: 150px; height: 150px; margin: 0 auto 1.4rem auto; display: flex; align-items: center; justify-content: center; }
#nx-load .r { position: absolute; inset: 0; border-radius: 50%; border: 5px solid transparent;
  border-top-color: #38bdf8; border-right-color: #6a8bff; animation: nxLSpin 1.1s linear infinite; }
#nx-load .r2 { inset: 13px; border-width: 4px; border-top-color: transparent; border-right-color: transparent;
  border-left-color: #a78bfa; border-bottom-color: #38bdf8; animation-duration: 1.8s; animation-direction: reverse; }
#nx-load .r3 { inset: -9px; border-width: 2px; border-top-color: rgba(56,189,248,.35); border-right-color: transparent; animation-duration: 2.6s; }
@keyframes nxLSpin { to { transform: rotate(360deg); } }
#nx-load img { width: 84px; height: 84px; border-radius: 20px; box-shadow: 0 0 28px rgba(56,130,255,.8); animation: nxLPulse 1.6s ease-in-out infinite; }
@keyframes nxLPulse { 0%,100% { transform: scale(1); } 50% { transform: scale(1.09); } }
#nx-load h2 { margin: 0; color: #fff; font-size: 1.55rem; font-weight: 800; }
#nx-load p { margin: .5rem 0 0 0; color: #b8cdf5; font-size: 1.02rem; }
#nx-load .msgs { position: relative; height: 26px; margin-top: 1.1rem; }
#nx-load .msgs span { position: absolute; left: 0; right: 0; color: #7fd4ff; font-weight: 600; letter-spacing: .03em; opacity: 0;
  animation: nxLMsg 12s infinite; }
@keyframes nxLMsg { 0% { opacity: 0; transform: translateY(8px); } 3%,15% { opacity: 1; transform: translateY(0); } 19%,100% { opacity: 0; transform: translateY(-6px); } }
#nx-load .bar { height: 6px; border-radius: 99px; margin-top: 1.4rem; background: rgba(255,255,255,.12); overflow: hidden; }
#nx-load .bar span { display: block; height: 100%; width: 40%; border-radius: 99px;
  background: linear-gradient(90deg, #38bdf8, #6a8bff, #a78bfa); animation: nxLBar 1.5s ease-in-out infinite; }
@keyframes nxLBar { 0% { margin-left: -40%; } 100% { margin-left: 100%; } }
#nx-load small { display: block; margin-top: 1rem; color: #7f97c8; }
</style>
<div id="nx-load"><div class="box">
  <div class="spin"><div class="r r3"></div><div class="r"></div><div class="r r2"></div>__LOGO__</div>
  <h2>Please wait, NEXORA is working on it</h2>
  <p>Analyzing every detail of your photo...</p>
  <div class="msgs">
    <span style="animation-delay:0s">🔍 Studying sharpness and fine details</span>
    <span style="animation-delay:2.4s">🔇 Cleaning noise and grain</span>
    <span style="animation-delay:4.8s">🙂 Keeping the real face natural and bright</span>
    <span style="animation-delay:7.2s">📐 Building a crisp 4K version</span>
    <span style="animation-delay:9.6s">✨ Polishing highlights and colors</span>
  </div>
  <div class="bar"><span></span></div>
  <small>Powerful 4K enhancement can take a little while. Please do not close this page.</small>
</div></div>
"""


def loading_html():
    logo = ""
    if logo_img is not None:
        small = logo_img.copy()
        small.thumbnail((200, 200), Image.LANCZOS)
        logo = f'<img src="{to_data_uri(small)}">'
    return LOADING_TEMPLATE.replace("__LOGO__", logo)


# ----------------------------------------------------------------------
# Cards: hero, analysis, result summary, empty state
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
        '<div class="nx-badges"><span>4K Ultra HD</span><span>AI Upscaling</span>'
        '<span>Smart Photo Analysis</span><span>Zoom-ready Clarity</span></div>'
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
        '<div><h3>🔬 NEXORA photo analysis</h3>'
        '<span style="color:#9db4de;font-size:.88rem">Quality score of your photo, and what it needs</span></div></div>'
        f'<div style="margin-top:.7rem">{chips}</div>'
        f'<ul class="nx-sug">{sug}</ul></div>'
    )


def result_summary_html(res):
    before, after = res["info"], res["after_info"]
    rows = ""
    for (name, v1, l1), (_, v2, l2) in zip(before["chips"], after["chips"]):
        rows += (f'<div class="nx-row"><span>{name}</span>'
                 f'<span><span class="nx-{l1}">{v1}</span> &nbsp;➜&nbsp; <span class="nx-{l2}">{v2}</span></span></div>')
    gain = after["score"] - before["score"]
    gain_txt = f"+{gain}" if gain >= 0 else str(gain)

    def cls(score):
        return "good" if score >= 75 else ("warn" if score >= 50 else "bad")

    return (
        '<div class="nx-card"><h3>📈 What NEXORA improved</h3>'
        f'<div class="nx-row"><span>Estimated quality score</span>'
        f'<span><span class="nx-{cls(before["score"])}">{before["score"]}</span> &nbsp;➜&nbsp; '
        f'<span class="nx-{cls(after["score"])}">{after["score"]}</span>'
        f' &nbsp;<small style="color:#8fd9ff">({gain_txt})</small></span></div>{rows}</div>'
    )


def stats_html(res):
    b, a = res["before"], res["after"]
    engine = "AI upscaler" if res["report"]["ai_used"] else "NEXORA engine"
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
        '<div class="nx-step"><div class="n">📤</div><b>1. Upload</b><br><small>Add any blurry, dark or old photo.</small></div>'
        '<div class="nx-step"><div class="n">🔬</div><b>2. Smart analysis</b><br><small>NEXORA checks sharpness, noise, light and color, then suggests fixes.</small></div>'
        '<div class="nx-step"><div class="n">🚀</div><b>3. Enhance to 4K</b><br><small>Zoom in to see the real clarity, then download.</small></div>'
        '</div>'
    )


# ----------------------------------------------------------------------
# Zoomable before / after viewer
# ----------------------------------------------------------------------
VIEWER_TEMPLATE = """
<style>
html, body { margin: 0; padding: 0; background: transparent; font-family: 'Segoe UI', Arial, sans-serif; color: #e8eefc; }
#wrap { max-width: __MAXW__px; margin: 0 auto; padding: 4px; }
#stage { position: relative; width: 100%; aspect-ratio: __AW__ / __AH__; overflow: hidden; border-radius: 18px;
  border: 2px solid #4f8cff; background: #000; cursor: grab; touch-action: none; user-select: none;
  box-shadow: 0 0 0 1px rgba(56,189,248,.25), 0 12px 40px rgba(20,60,200,.35); }
#stage.drag { cursor: grabbing; }
#layer { position: absolute; inset: 0; transform-origin: 0 0; will-change: transform; }
#layer img { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; -webkit-user-drag: none; }
#line { position: absolute; top: 0; bottom: 0; width: 3px; background: #fff; box-shadow: 0 0 8px rgba(0,0,0,.7); pointer-events: none; }
.tag { position: absolute; top: 10px; padding: 3px 11px; border-radius: 8px; background: rgba(0,0,0,.62); color: #fff;
  font: 700 12px sans-serif; pointer-events: none; z-index: 3; letter-spacing: .05em; }
#zl { position: absolute; right: 10px; bottom: 10px; padding: 3px 11px; border-radius: 8px; background: rgba(0,0,0,.62); color: #cfe0ff;
  font: 700 12px sans-serif; z-index: 3; pointer-events: none; }
#ctl { display: flex; align-items: center; gap: 10px; margin-top: 12px; flex-wrap: wrap; }
button { cursor: pointer; border: 1px solid rgba(120,170,255,.6); background: linear-gradient(145deg, #15276b, #0c1a47); color: #fff;
  border-radius: 10px; padding: 7px 14px; font: 700 14px sans-serif; }
button:hover { background: linear-gradient(145deg, #1d3a9a, #122a70); }
input[type=range] { flex: 1; min-width: 160px; accent-color: #38bdf8; }
.hint { color: #8fa8dc; font-size: 12.5px; margin-top: 8px; text-align: center; }
</style>
<div id="wrap">
  <div id="stage">
    <div id="layer">
      <img id="after" src="__AFTER__">
      <img id="before" src="__BEFORE__">
      <div id="line"></div>
    </div>
    <span class="tag" style="left:10px">BEFORE</span><span class="tag" style="right:10px">AFTER</span>
    <span id="zl">100%</span>
  </div>
  <div id="ctl">
    <button id="zo">−</button><button id="zi">+</button><button id="zr">Reset</button>
    <span style="color:#9db4de;font-size:13px">Before</span>
    <input type="range" id="rg" min="0" max="100" value="50">
    <span style="color:#9db4de;font-size:13px">After</span>
  </div>
  <div class="hint">🔍 Scroll or use + / − to zoom &nbsp;•&nbsp; Drag the photo to move &nbsp;•&nbsp; Slide to compare &nbsp;•&nbsp; Double-click to zoom fast</div>
</div>
<script>
(function () {
  var stage = document.getElementById('stage'), layer = document.getElementById('layer');
  var before = document.getElementById('before'), line = document.getElementById('line');
  var zl = document.getElementById('zl'), rg = document.getElementById('rg');
  var z = 1, tx = 0, ty = 0, p = 50, MAXZ = 8;
  function clamp() {
    var W = stage.clientWidth, H = stage.clientHeight;
    tx = Math.min(0, Math.max(W - W * z, tx)); ty = Math.min(0, Math.max(H - H * z, ty));
  }
  function apply() {
    clamp();
    layer.style.transform = 'translate(' + tx + 'px,' + ty + 'px) scale(' + z + ')';
    before.style.clipPath = 'inset(0 ' + (100 - p) + '% 0 0)';
    line.style.left = p + '%'; line.style.width = (3 / z) + 'px';
    zl.textContent = Math.round(z * 100) + '%';
  }
  function zoomAt(mx, my, nz) {
    nz = Math.min(MAXZ, Math.max(1, nz));
    tx = mx - (mx - tx) * (nz / z); ty = my - (my - ty) * (nz / z); z = nz; apply();
  }
  stage.addEventListener('wheel', function (e) {
    e.preventDefault();
    var r = stage.getBoundingClientRect();
    zoomAt(e.clientX - r.left, e.clientY - r.top, z * (e.deltaY < 0 ? 1.2 : 1 / 1.2));
  }, { passive: false });
  var drag = false, sx = 0, sy = 0;
  stage.addEventListener('pointerdown', function (e) { drag = true; sx = e.clientX; sy = e.clientY; stage.classList.add('drag'); stage.setPointerCapture(e.pointerId); });
  stage.addEventListener('pointermove', function (e) { if (!drag) return; tx += e.clientX - sx; ty += e.clientY - sy; sx = e.clientX; sy = e.clientY; apply(); });
  function end() { drag = false; stage.classList.remove('drag'); }
  stage.addEventListener('pointerup', end); stage.addEventListener('pointercancel', end);
  stage.addEventListener('dblclick', function (e) {
    var r = stage.getBoundingClientRect();
    if (z > 1.05) { z = 1; tx = 0; ty = 0; apply(); } else { zoomAt(e.clientX - r.left, e.clientY - r.top, 3); }
  });
  rg.addEventListener('input', function () { p = +rg.value; apply(); });
  document.getElementById('zi').onclick = function () { zoomAt(stage.clientWidth / 2, stage.clientHeight / 2, z * 1.5); };
  document.getElementById('zo').onclick = function () { zoomAt(stage.clientWidth / 2, stage.clientHeight / 2, z / 1.5); };
  document.getElementById('zr').onclick = function () { z = 1; tx = 0; ty = 0; apply(); };
  function fit() { try { window.frameElement.style.height = document.body.scrollHeight + 'px'; } catch (e) {} }
  if (window.ResizeObserver) { new ResizeObserver(fit).observe(document.body); }
  window.addEventListener('load', fit); apply(); fit();
})();
</script>
"""


def build_viewer(before: Image.Image, after: Image.Image):
    """Return (html, iframe_height) for the zoomable before/after viewer."""
    aw, ah = after.size
    a = after.copy()
    a.thumbnail((config.UHD_SIDE, config.UHD_SIDE), Image.LANCZOS)
    b = before.copy()
    b.thumbnail((1600, 1600), Image.LANCZOS)
    max_w = int(min(1100, 760.0 * aw / ah))
    html = (VIEWER_TEMPLATE
            .replace("__AFTER__", to_data_uri(a, 90))
            .replace("__BEFORE__", to_data_uri(b, 88))
            .replace("__AW__", str(aw)).replace("__AH__", str(ah))
            .replace("__MAXW__", str(max_w)))
    height = int(min(max_w, 900) * ah / aw) + 120
    return html, height


theme.apply_settings()
if st.session_state.get("s_splash", True):
    show_splash()
auth.require_login(logo_img)


# ----------------------------------------------------------------------
# Sidebar - logo + settings
# ----------------------------------------------------------------------
with st.sidebar:
    if logo_img is not None:
        st.image(logo_img, width=150)

    theme.sidebar_panel()

    st.header("⚙️ Settings")

    st.selectbox("Enhancement mode", list(config.MODES.keys()), key="k_mode")
    st.caption(config.MODES[st.session_state.k_mode])

    st.slider("Strength", 0, 100, key="k_strength", help="How strong the enhancement is.")
    st.selectbox("Output size", config.SIZE_OPTIONS, key="k_size",
                 help="4K Ultra HD makes the photo 3840 pixels wide/tall so it stays clear when zoomed.")
    st.toggle("Face care (keeps the real face)", key="k_face")

    st.markdown("**🤖 NEXORA AI MODULE**")

    ai_info = ai_status()
    AI_READY = ai_info.get("available", False)

    if AI_READY:
        st.success("Real-ESRGAN AI engine is ready")
    else:
        st.error("AI engine is unavailable")
        st.caption(str(ai_info.get("error", "Unknown AI error")))

    st.toggle(
        "Use AI Enhancement",
        key="k_ai",
        disabled=not AI_READY,
        help="Uses the Real-ESRGAN deep-learning image upscaler."
    )

    st.selectbox(
        "AI model",
        list(AI_MODELS.keys()),
        key="k_ai_model",
        disabled=(not st.session_state.k_ai) or (not AI_READY)
    )

    with st.expander("🎛️ Fine-tune"):
        st.slider("Face brightness", 0, 100, key="k_glow",
                  help="Makes faces brighter and cleaner. Natural skin tone is kept.")
        st.slider("Highlights", 0, 100, key="k_hl", help="Makes bright areas glow and pop.")
        st.slider("Color richness", 0, 100, key="k_viv")
        st.slider("Zoom clarity (detail)", 0, 100, key="k_clar",
                  help="Higher = more fine detail when you zoom in.")

    st.divider()
    st.caption(f"Images are deleted automatically after {config.RETENTION_HOURS} hours.")


# ----------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------
st.markdown(hero_html(), unsafe_allow_html=True)
loading_slot = st.empty()      # the loading screen is shown here while enhancing

tab_enhance, tab_studio, tab_history, tab_about = st.tabs(
    ["✨ Enhance", "🎨 Pro Edit Studio", "🕘 History", "ℹ️ About"]
)


# ----------------------------------------------------------------------
# TAB 1 - Enhance
# ----------------------------------------------------------------------
def run_enhancement(original, info, eff_scale, name):
    """Enhance the photo while the loading screen is visible."""
    ss = st.session_state
    loading_slot.markdown(loading_html(), unsafe_allow_html=True)
    try:
        upscaler = None
        if ss.k_ai and ml_available():
            model = ss.k_ai_model
            upscaler = lambda bgr, sc: ml_upscale(bgr, sc, model)

        t0 = time.time()
        enhanced, report = enhance_image(
            original, mode=ss.k_mode, strength=ss.k_strength, scale=eff_scale,
            face_fix=ss.k_face, highlights=ss.k_hl, vividness=ss.k_viv,
            clarity=ss.k_clar, face_glow=ss.k_glow, info=info, upscaler=upscaler,
        )
        after_info = analyze_image(enhanced)
        save_result(name, original, enhanced, ss.k_mode, eff_scale)
        viewer_html, viewer_h = build_viewer(original, enhanced)
        png_bytes = image_to_bytes(enhanced, "PNG")
        jpg_bytes = image_to_bytes(enhanced, "JPEG")
        ss.result = {
            "before": original, "after": enhanced, "report": report,
            "secs": time.time() - t0, "name": name,
            "info": info, "after_info": after_info,
            "viewer_html": viewer_html, "viewer_h": viewer_h,
            "png": png_bytes, "jpg": jpg_bytes,
        }
        return True, None
    except Exception as e:
        return False, str(e)
    finally:
        loading_slot.empty()


with tab_enhance:
    uploaded = st.file_uploader(
        "Upload a photo (blurry, dark, old or low-quality works best)",
        type=config.ALLOWED_TYPES,
    )

    if uploaded is None:
        st.session_state.result = None
        st.session_state.source_key = None
        st.session_state.analysis = None
        st.markdown(empty_state_html(), unsafe_allow_html=True)
    elif uploaded.size > config.MAX_UPLOAD_MB * 1024 * 1024:
        st.error(f"File is too large. Maximum size is {config.MAX_UPLOAD_MB} MB.")
    else:
        key = f"{uploaded.name}-{uploaded.size}"
        if st.session_state.source_key != key:
            st.session_state.source_key = key
            st.session_state.result = None
            st.session_state.analysis = None

        try:
            original = load_image(uploaded)
        except Exception:
            st.error("Could not read this image. Please try another file.")
            original = None

        if original is not None:
            w, h = original.size

            # Automatic analysis as soon as the photo is uploaded
            if st.session_state.analysis is None:
                with st.spinner("Analyzing your photo..."):
                    st.session_state.analysis = analyze_image(original)
            info = st.session_state.analysis

            eff_scale = target_scale(st.session_state.k_size, w, h)
            out_w, out_h = int(round(w * eff_scale)), int(round(h * eff_scale))

            if st.session_state.result is None:
                c1, c2 = st.columns([1, 1.1], gap="large")
                with c1:
                    st.image(original, caption=f"Your photo • {w} × {h}px", use_container_width=True)
                with c2:
                    st.markdown(analysis_card_html(info), unsafe_allow_html=True)
                    st.caption(f"Output: **{out_w} × {out_h}px** • Mode: **{st.session_state.k_mode}**")
                    b1, b2 = st.columns(2)
                    with b1:
                        st.button("🎯 Use recommended settings", on_click=apply_recommended,
                                  use_container_width=True)
                    with b2:
                        go = st.button("✨ Enhance Image", type="primary", use_container_width=True)

                if go:
                    ok, err = run_enhancement(original, info, eff_scale, uploaded.name)
                    if ok:
                        rep = st.session_state.result["report"]
                        if st.session_state.k_ai and rep["ai_error"]:
                            st.session_state.ai_note = rep["ai_error"]
                        else:
                            st.session_state.ai_note = None
                        st.rerun()
                    else:
                        st.error(f"Enhancement failed: {err}")

            res = st.session_state.result
            if res is not None:
                rep = res["report"]
                st.markdown(
                    '<div class="nx-card"><div class="nx-ok"><span class="big">✅</span><div>'
                    f'<h3 style="margin:0">Enhancement complete</h3>'
                    f'<span style="color:#9db4de">Your photo is now {res["after"].width} × {res["after"].height}px '
                    f'with clearer detail, brighter highlights and richer colors.</span></div></div></div>',
                    unsafe_allow_html=True,
                )
                if st.session_state.get("ai_note"):
                    st.warning("The AI upscaler could not run, so the NEXORA engine was used instead. "
                               f"Reason: {st.session_state.ai_note}")

                components.html(res["viewer_html"], height=res["viewer_h"])
                st.markdown(stats_html(res), unsafe_allow_html=True)

                d1, d2 = st.columns(2)
                stem = Path(res["name"]).stem
                with d1:
                    st.download_button("⬇️ Download 4K (PNG, best quality)", data=res["png"],
                                       file_name=f"{stem}_nexora.png", mime="image/png",
                                       type="primary", use_container_width=True)
                with d2:
                    st.download_button("⬇️ Download JPEG (smaller file)", data=res["jpg"],
                                       file_name=f"{stem}_nexora.jpg", mime="image/jpeg",
                                       use_container_width=True)

                st.markdown(result_summary_html(res), unsafe_allow_html=True)

                if st.button("🔄 Try other settings"):
                    st.session_state.result = None
                    st.rerun()


# ----------------------------------------------------------------------
# TAB 2 - History
# ----------------------------------------------------------------------
with tab_studio:
    edit_studio.render(
        viewer_builder=build_viewer,
        load_image=load_image,
        enhanced_result=st.session_state.get("result"),
    )


with tab_history:
    st.subheader("Your recent enhancements")
    st.caption(f"Photos are kept for {config.RETENTION_HOURS} hours, then deleted automatically.")

    records = database.get_history(limit=9, owner=auth.current_owner())
    if not records:
        st.info("No enhanced photos yet.")
    else:
        cols = st.columns(3)
        for i, rec in enumerate(records):
            with cols[i % 3]:
                st.markdown('<div class="hist-card">', unsafe_allow_html=True)
                enhanced_path = Path(rec["enhanced_path"])
                if enhanced_path.exists():
                    st.image(history_thumb(str(enhanced_path), enhanced_path.stat().st_mtime))
                    st.write(f"**{rec['original_name']}**")
                    st.caption(f"{rec['mode']} • {rec['scale']}x")

                    try:
                        left = datetime.fromisoformat(rec["expires_at"]) - datetime.now()
                        hrs = max(0, int(left.total_seconds() // 3600))
                        st.caption(f"⏳ Deleted in ~{hrs}h")
                    except Exception:
                        pass

                    b1, b2 = st.columns(2)
                    mime = "image/png" if enhanced_path.suffix.lower() == ".png" else "image/jpeg"
                    with b1:
                        st.download_button("⬇️", data=enhanced_path.read_bytes(),
                                           file_name=enhanced_path.name, mime=mime,
                                           key=f"dl_{rec['id']}")
                    with b2:
                        if st.button("🗑️", key=f"del_{rec['id']}"):
                            database.delete_record(rec["id"])
                            st.rerun()
                else:
                    st.caption("File no longer available.")
                st.markdown("</div>", unsafe_allow_html=True)


# ----------------------------------------------------------------------
# TAB 3 - About
# ----------------------------------------------------------------------
with tab_about:
    st.subheader(f"About {config.APP_NAME}")
    st.write(
        "NEXORA Smart Image Lab is an AI-powered web app that analyzes a photo, tells you what it "
        "needs, and then sharpens it, reduces noise, brightens faces naturally, boosts highlights "
        "and upscales it to a zoom-ready 4K image."
    )
    st.markdown(
        """
        **How it works**
        1. Upload a photo. NEXORA analyzes it automatically and suggests fixes
        2. Choose a mode, or use the recommended settings
        3. Click **Enhance Image** and wait while NEXORA works
        4. Zoom in, compare before/after, and download the 4K result

        **Built with:** Python • Streamlit • OpenCV (with deep-learning super-resolution) • Pillow • SQLite
        """
    )
    st.caption("Final Year Project • BSCS • NUML University, Peshawar Campus")
