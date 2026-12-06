"""
NEXORA Smart Image Lab - edit_studio.py
NEXORA PRO EDIT STUDIO: real manual photo editing, non-destructive.

* Your original photo is never changed. Every slider is stored as a number and the
  result is always built again from the original (no damage from repeated edits).
* Every slider changes real pixels with OpenCV / NumPy. Nothing is simulated.
* Undo, Redo, reset one slider, reset all, save / load settings, export PNG / JPEG / WEBP.

Used by app.py:
    edit_studio.render(viewer_builder=..., load_image=..., enhanced_result=...)
"""
import io
import json
import math
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

import config
from enhancement_engine import analyze_image, _noise_sigma

# st.fragment (Streamlit 1.37+) re-runs only the studio when a slider moves.
_fragment = getattr(st, "fragment", None) or (lambda f: f)

# ----------------------------------------------------------------------
# Adjustment definitions: key, label, min, max, default, step, group, help
# ----------------------------------------------------------------------
PARAMS = [
    ("exposure", "Exposure (EV)", -3.0, 3.0, 0.0, 0.05, "Basic",
     "Overall light, like changing the camera exposure. +1 doubles the light."),
    ("brightness", "Brightness", -100, 100, 0, 1, "Basic", "Simple lighter / darker."),
    ("contrast", "Contrast", -100, 100, 0, 1, "Basic", "Difference between dark and bright areas."),
    ("saturation", "Saturation", -100, 100, 0, 1, "Basic", "All colors stronger or weaker. -100 = black and white."),
    ("vibrance", "Vibrance", -100, 100, 0, 1, "Basic", "Boosts dull colors more than colors that are already strong."),
    ("highlights", "Highlights", -100, 100, 0, 1, "Light", "Bright areas. Minus recovers detail in bright sky."),
    ("shadows", "Shadows", -100, 100, 0, 1, "Light", "Dark areas. Plus reveals detail in the shadows."),
    ("gamma", "Gamma", 0.5, 2.0, 1.0, 0.01, "Light", "Mid-tone brightness. Above 1 = brighter mid-tones."),
    ("temperature", "Temperature", -100, 100, 0, 1, "Light", "Minus = cooler (blue). Plus = warmer (yellow)."),
    ("tint", "Tint", -100, 100, 0, 1, "Light", "Minus = greener. Plus = more magenta."),
    ("sharpness", "Sharpness", 0, 100, 0, 1, "Detail", "Makes fine edges crisper (luminance only, no color halos)."),
    ("clarity", "Clarity", -100, 100, 0, 1, "Detail", "Local contrast in the mid-tones. Plus = punchier texture."),
    ("noise", "Noise reduction", 0, 100, 0, 1, "Detail", "Removes grain and noise (slower on big photos)."),
    ("dehaze", "Dehaze", 0, 100, 0, 1, "Detail", "Removes fog or haze using a dark-channel estimate."),
    ("fade", "Fade", 0, 100, 0, 1, "Detail", "Lifts the blacks for a soft, matte film look."),
    ("vignette", "Vignette", -100, 100, 0, 1, "Detail", "Plus = darker corners. Minus = lighter corners."),
]
DEFAULTS = {p[0]: p[4] for p in PARAMS}
META = {p[0]: p for p in PARAMS}
GROUPS = [("Basic", "☀️ Basic"), ("Light", "💡 Light and color"), ("Detail", "🔍 Detail and effects")]
PREVIEW_SIDE = 1000


# ----------------------------------------------------------------------
# The editing engine (pure NumPy / OpenCV, no Streamlit needed)
# ----------------------------------------------------------------------
def _luma(x):
    return 0.2126 * x[:, :, 0] + 0.7152 * x[:, :, 1] + 0.0722 * x[:, :, 2]


def _smoothstep(x, a, b):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _dehaze(x, amount):
    """Dark-channel-prior dehazing. amount 0..1."""
    h, w = x.shape[:2]
    r = 400.0 / max(h, w)
    small = cv2.resize(x, (max(8, int(w * r)), max(8, int(h * r))), interpolation=cv2.INTER_AREA) if r < 1 else x
    k = max(3, int(0.03 * max(small.shape[:2])) | 1)
    kernel = np.ones((k, k), np.uint8)
    dark = cv2.erode(small.min(axis=2), kernel)
    n = max(1, int(dark.size * 0.001))
    idx = np.argpartition(dark.ravel(), -n)[-n:]
    atmos = np.clip(small.reshape(-1, 3)[idx].mean(axis=0), 0.55, 1.0)
    norm_dark = cv2.erode((small / atmos).min(axis=2), kernel)
    t = np.clip(1.0 - 0.95 * amount * norm_dark, 0.25, 1.0)
    t = cv2.GaussianBlur(t, (0, 0), max(1.0, k / 3.0))
    t = cv2.resize(t, (w, h), interpolation=cv2.INTER_LINEAR) if t.shape[:2] != (h, w) else t
    return np.clip((x - atmos) / t[:, :, None] + atmos, 0.0, 1.0)


def apply_adjustments(rgb, params, cache=None):
    """
    rgb    : uint8 array (H, W, 3), RGB. It is never modified.
    params : dict with the slider values (missing keys use the default)
    cache  : optional dict used to remember the slow denoise result
    returns: new uint8 array (H, W, 3)
    """
    p = dict(DEFAULTS)
    p.update(params or {})
    h, w = rgb.shape[:2]
    out = rgb

    # 1) noise reduction (on 8-bit pixels; the result is remembered in the cache)
    if p["noise"] > 0:
        key = ("dn", id(rgb), rgb.shape, int(p["noise"]))
        if cache is not None and key in cache:
            out = cache[key]
        else:
            strength = 2.0 + 10.0 * p["noise"] / 100.0
            big = h * w > 2_500_000
            out = cv2.fastNlMeansDenoisingColored(
                np.ascontiguousarray(rgb), None, strength, strength, 5 if big else 7, 11 if big else 21)
            if cache is not None:
                cache.clear()
                cache[key] = out

    if all(p[k] == DEFAULTS[k] for k in DEFAULTS if k != "noise"):
        return out.copy()

    x = out.astype(np.float32) / 255.0

    # 2) exposure (in linear light, like a real camera)
    if p["exposure"]:
        x = np.power(np.power(np.clip(x, 0, 1), 2.2) * (2.0 ** p["exposure"]), 1 / 2.2)

    # 3) dehaze
    if p["dehaze"] > 0:
        x = _dehaze(np.clip(x, 0, 1), p["dehaze"] / 100.0)

    # 4) brightness and gamma
    if p["brightness"]:
        x = x + (p["brightness"] / 100.0) * 0.4
    if p["gamma"] != 1.0:
        x = np.power(np.clip(x, 0, 1), 1.0 / p["gamma"])

    # 5) highlights and shadows (masks come from the brightness of each pixel)
    if p["highlights"] or p["shadows"]:
        lum = _luma(np.clip(x, 0, 1))
        if p["highlights"]:
            x = x + (p["highlights"] / 100.0) * 0.35 * _smoothstep(lum, 0.45, 1.0)[:, :, None]
        if p["shadows"]:
            x = x + (p["shadows"] / 100.0) * 0.35 * (1.0 - _smoothstep(lum, 0.0, 0.55))[:, :, None]

    # 6) contrast
    if p["contrast"]:
        x = (x - 0.5) * (1.0 + p["contrast"] / 100.0) + 0.5

    # 7) white balance: temperature and tint
    if p["temperature"] or p["tint"]:
        t, g = p["temperature"] / 100.0, p["tint"] / 100.0
        x = x * np.array([(1 + 0.22 * t) * (1 + 0.06 * g), 1 - 0.10 * g, (1 - 0.22 * t) * (1 + 0.06 * g)],
                         np.float32)

    # 8) saturation and vibrance
    if p["saturation"] or p["vibrance"]:
        x = np.clip(x, 0, 1)
        if p["saturation"]:
            lum = _luma(x)[:, :, None]
            x = lum + (x - lum) * (1.0 + p["saturation"] / 100.0)
        if p["vibrance"]:
            x = np.clip(x, 0, 1)
            lum = _luma(x)[:, :, None]
            s = (x.max(axis=2) - x.min(axis=2))[:, :, None]
            x = lum + (x - lum) * (1.0 + (p["vibrance"] / 100.0) * (1.0 - s))

    # 9) clarity (local contrast) and sharpness - on lightness only, so no color halos
    if p["clarity"] or p["sharpness"]:
        x = np.clip(x, 0, 1)
        size = max(h, w)
        lum = _luma(x)
        if p["clarity"]:
            blur = cv2.GaussianBlur(lum, (0, 0), 0.012 * size + 1.0)
            mid = 1.0 - (2.0 * np.abs(lum - 0.5)) ** 2
            x = x + ((p["clarity"] / 100.0) * 0.9 * (lum - blur) * mid)[:, :, None]
            lum = _luma(np.clip(x, 0, 1))
        if p["sharpness"]:
            blur = cv2.GaussianBlur(lum, (0, 0), max(0.6, size / 1000.0))
            d = lum - blur
            d = np.sign(d) * np.maximum(np.abs(d) - 0.004, 0.0)      # ignore tiny noise
            x = x + ((p["sharpness"] / 100.0) * 2.0 * d)[:, :, None]

    # 10) fade (matte blacks)
    if p["fade"]:
        f = p["fade"] / 100.0
        lift = 0.18 * f
        x = np.clip(x, 0, 1) * (1.0 - lift) + lift
        x = (x - 0.5) * (1.0 - 0.15 * f) + 0.5

    # 11) vignette
    if p["vignette"]:
        ys = ((np.arange(h, dtype=np.float32) - h / 2.0) / (h / 2.0))[:, None]
        xs = ((np.arange(w, dtype=np.float32) - w / 2.0) / (w / 2.0))[None, :]
        m = _smoothstep(np.sqrt(xs * xs + ys * ys) / 1.4142, 0.35, 1.0)[:, :, None]
        v = p["vignette"] / 100.0
        x = np.clip(x, 0, 1)
        x = x * (1.0 - 0.85 * v * m) if v > 0 else x + (-v) * 0.6 * m * (1.0 - x)

    return np.clip(x * 255.0 + 0.5, 0, 255).astype(np.uint8)


def suggest_params(info):
    """Slider values chosen from the real photo analysis (the 'Smart Auto' button)."""
    p = dict(DEFAULTS)
    # exposure: how many EV bring the average lightness toward a pleasant level (partial, to protect highlights)
    factor = (118.0 / max(info["brightness"], 15.0)) ** 0.75
    p["exposure"] = round(float(np.clip(2.2 * math.log2(factor), -1.5, 2.0)), 2)
    p["contrast"] = int(np.clip((150.0 - info["contrast_range"]) / 2.0, 8, 35)) if info["low_contrast"] else 8
    p["shadows"] = 45 if info["dark"] else 15
    p["highlights"] = -35 if info["blown"] else 10
    p["saturation"] = 10
    p["vibrance"] = 45 if info["dull"] else 20
    p["sharpness"] = int(35 + 45 * info["blur_need"])
    p["clarity"] = int(20 + 30 * info["blur_need"])
    p["noise"] = int(np.clip((info["noise"] - 2.0) / 6.0, 0, 1) * 70)
    return p


def measure(rgb):
    """Real measurements of a photo (nothing is estimated from random numbers)."""
    h, w = rgb.shape[:2]
    lum = (_luma(rgb.astype(np.float32) / 255.0) * 255.0)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    r = 800.0 / max(h, w)
    g_small = cv2.resize(gray, None, fx=r, fy=r, interpolation=cv2.INTER_AREA) if r < 1 else gray
    p1, p99 = np.percentile(lum, (1, 99))
    return {
        "Brightness (0-255)": float(lum.mean()),
        "Contrast (p99 - p1)": float(p99 - p1),
        "Saturation (0-255)": float(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 1].mean()),
        "Sharpness (Laplacian)": float(cv2.Laplacian(g_small, cv2.CV_64F).var()),
        "Noise estimate": float(_noise_sigma(gray)),
        "Underexposed pixels %": float((lum < 40).mean() * 100),
        "Normal pixels %": float(((lum >= 40) & (lum <= 215)).mean() * 100),
        "Overexposed pixels %": float((lum > 215).mean() * 100),
    }


def encode(arr, fmt, quality=95):
    """Encode an RGB array as PNG, JPEG or WEBP bytes."""
    im = Image.fromarray(arr)
    buf = io.BytesIO()
    fmt = fmt.upper()
    if fmt == "PNG":
        im.save(buf, "PNG", compress_level=3)
    elif fmt == "JPEG":
        im.save(buf, "JPEG", quality=int(quality), subsampling=0, optimize=True)
    elif fmt == "WEBP":
        im.save(buf, "WEBP", quality=int(quality), method=4)
    else:
        raise ValueError("Unsupported format")
    return buf.getvalue()


FORMATS = {"PNG": ("png", "image/png"), "JPEG": ("jpg", "image/jpeg"), "WEBP": ("webp", "image/webp")}


# ----------------------------------------------------------------------
# Settings helpers (undo / redo / reset)
# ----------------------------------------------------------------------
def _coerce(key, value):
    _, _, lo, hi, default, _, _, _ = META[key]
    try:
        v = float(value)
    except (TypeError, ValueError):
        v = float(default)
    v = min(max(v, lo), hi)
    return float(round(v, 3)) if isinstance(default, float) else int(round(v))


def _set_params(params):
    for k in DEFAULTS:
        st.session_state["ps_" + k] = _coerce(k, params.get(k, DEFAULTS[k]))


def current_params():
    return {k: _coerce(k, st.session_state.get("ps_" + k, DEFAULTS[k])) for k in DEFAULTS}


def _track_history(params):
    """Remember each change so Undo / Redo work."""
    ss = st.session_state
    last = ss.get("ps_last")
    if last is None:
        ss["ps_last"] = dict(params)
        return
    if params != last:
        undo = ss.setdefault("ps_undo", [])
        undo.append(dict(last))
        del undo[:-60]
        ss["ps_redo"] = []
        ss["ps_last"] = dict(params)


def _undo():
    ss = st.session_state
    if not ss.get("ps_undo"):
        return
    ss.setdefault("ps_redo", []).append(dict(ss.get("ps_last", DEFAULTS)))
    prev = ss["ps_undo"].pop()
    _set_params(prev)
    ss["ps_last"] = dict(prev)


def _redo():
    ss = st.session_state
    if not ss.get("ps_redo"):
        return
    ss.setdefault("ps_undo", []).append(dict(ss.get("ps_last", DEFAULTS)))
    nxt = ss["ps_redo"].pop()
    _set_params(nxt)
    ss["ps_last"] = dict(nxt)


def _reset_one(key):
    st.session_state["ps_" + key] = DEFAULTS[key]


def _reset_all():
    _set_params(DEFAULTS)


def _smart_auto():
    info = st.session_state.get("ps_info")
    if info:
        _set_params(suggest_params(info))


def _load_json():
    f = st.session_state.get("ps_json")
    if f is None:
        return
    try:
        data = json.loads(f.getvalue().decode("utf-8"))
        if isinstance(data, dict):
            _set_params({k: data[k] for k in DEFAULTS if k in data})
    except Exception:
        st.session_state["ps_json_error"] = True


# ----------------------------------------------------------------------
# Loading a photo into the studio
# ----------------------------------------------------------------------
def _set_source(img, name, sig):
    ss = st.session_state
    ss["ps_orig"] = img.convert("RGB")
    prev = ss["ps_orig"].copy()
    prev.thumbnail((PREVIEW_SIDE, PREVIEW_SIDE), Image.LANCZOS)
    ss["ps_prev_arr"] = np.array(prev)
    ss["ps_name"] = name
    ss["ps_src_id"] = sig
    _set_params(DEFAULTS)
    ss["ps_last"] = dict(DEFAULTS)
    ss["ps_undo"], ss["ps_redo"] = [], []
    ss["ps_export"] = None
    ss["ps_cache"] = {}
    try:
        ss["ps_info"] = analyze_image(prev)
    except Exception:
        ss["ps_info"] = None
    try:
        ss["ps_m0"] = measure(ss["ps_prev_arr"])
    except Exception:
        ss["ps_m0"] = None


def _clear_source():
    ss = st.session_state
    for k in ("ps_orig", "ps_prev_arr", "ps_name", "ps_src_id", "ps_info", "ps_m0", "ps_export", "ps_cache"):
        ss[k] = None


# ----------------------------------------------------------------------
# The studio screen
# ----------------------------------------------------------------------
HEADER_HTML = (
    '<div class="nx-card"><h3>🎨 NEXORA PRO EDIT STUDIO</h3>'
    '<span style="color:#9db4de">Professional manual editing. Your original photo is never changed: '
    'every slider is stored as a number and the result is rebuilt from the original, so there is no '
    'quality loss from repeated edits. Every slider changes the real pixels.</span></div>'
)


def _measure_table(m0, m1):
    rows = ["| Measure | Original | Edited |", "|---|---|---|"]
    for name in m0:
        rows.append(f"| {name} | {m0[name]:.1f} | {m1[name]:.1f} |")
    return "\n".join(rows)


@_fragment
def _studio(viewer_builder=None):
    ss = st.session_state
    orig_prev = ss["ps_prev_arr"]
    for k in DEFAULTS:
        ss.setdefault("ps_" + k, DEFAULTS[k])
    ss.setdefault("ps_fmt", "PNG")
    ss.setdefault("ps_q", 95)
    ss.setdefault("ps_compare", False)
    ss.setdefault("ps_zoom", False)

    # --- toolbar ---------------------------------------------------------
    t1, t2, t3, t4 = st.columns(4)
    t1.button("↶ Undo", key="ps_b_undo", on_click=_undo, disabled=not ss.get("ps_undo"), use_container_width=True)
    t2.button("↷ Redo", key="ps_b_redo", on_click=_redo, disabled=not ss.get("ps_redo"), use_container_width=True)
    t3.button("↺ Reset all", key="ps_b_reset", on_click=_reset_all, use_container_width=True)
    t4.button("✨ Smart Auto", key="ps_b_auto", on_click=_smart_auto, disabled=not ss.get("ps_info"),
              use_container_width=True, help="Sets the sliders from a real analysis of your photo. You can fine-tune after.")

    left, right = st.columns([3, 2], gap="large")

    # --- sliders -----------------------------------------------------------
    with right:
        for gkey, glabel in GROUPS:
            with st.expander(glabel, expanded=(gkey == "Basic")):
                for key, label, lo, hi, default, step, group, help_ in PARAMS:
                    if group != gkey:
                        continue
                    c1, c2 = st.columns([6, 1])
                    c1.slider(label, min_value=lo, max_value=hi, step=step, key="ps_" + key, help=help_)
                    c2.button("↺", key="ps_r_" + key, on_click=_reset_one, args=(key,), help="Reset " + label)

    params = current_params()
    _track_history(params)
    edited = apply_adjustments(orig_prev, params, ss.get("ps_cache"))

    # --- preview ---------------------------------------------------------
    with left:
        st.toggle("Compare with original (side by side)", key="ps_compare")
        if ss["ps_compare"]:
            a, b = st.columns(2)
            a.image(orig_prev, caption="Original", use_container_width=True)
            b.image(edited, caption="Edited", use_container_width=True)
        else:
            st.image(edited, caption="Live preview (reduced size for speed; export is full quality)",
                     use_container_width=True)

    # --- measurements ----------------------------------------------------
    with left:
        with st.expander("📊 Real measurements (original → edited)"):
            m0 = ss.get("ps_m0")
            if m0:
                st.markdown(_measure_table(m0, measure(edited)))
            st.caption("Higher Laplacian sharpness can also mean more noise, so read it together with the noise estimate.")

    # --- zoom viewer -----------------------------------------------------
    st.toggle("🔍 Zoom viewer at full quality (slower)", key="ps_zoom")
    if ss["ps_zoom"] and viewer_builder is not None:
        with st.spinner("Building the full-quality zoom view..."):
            full = apply_adjustments(np.array(ss["ps_orig"]), params, None)
            html, height = viewer_builder(ss["ps_orig"], Image.fromarray(full))
        components.html(html, height=height)

    # --- export ----------------------------------------------------------
    st.markdown("#### 💾 Export")
    e1, e2, e3 = st.columns(3)
    fmt = e1.selectbox("Format", list(FORMATS.keys()), key="ps_fmt")
    quality = e2.slider("Quality", 60, 100, key="ps_q", disabled=(fmt == "PNG"),
                        help="PNG is lossless. JPEG and WEBP use this quality.")
    sig = json.dumps([params, fmt, int(quality), ss.get("ps_src_id")], sort_keys=True)
    if e3.button("Prepare full-quality file", key="ps_prep", use_container_width=True):
        with st.spinner("Processing the full-resolution photo..."):
            try:
                full = apply_adjustments(np.array(ss["ps_orig"]), params, None)
                ext, mime = FORMATS[fmt]
                ss["ps_export"] = {"sig": sig, "data": encode(full, fmt, quality), "mime": mime,
                                   "name": f"{Path(ss.get('ps_name') or 'photo').stem}_edited.{ext}",
                                   "size": (full.shape[1], full.shape[0])}
            except Exception as e:
                ss["ps_export"] = None
                st.error(f"Export failed: {e}")
    exp = ss.get("ps_export")
    if exp and exp["sig"] == sig:
        st.download_button(f"⬇️ Download {exp['name']} ({exp['size'][0]} × {exp['size'][1]})",
                           data=exp["data"], file_name=exp["name"], mime=exp["mime"],
                           type="primary", use_container_width=True, key="ps_dl")
    elif exp:
        st.caption("Settings changed since the file was prepared. Click “Prepare full-quality file” again.")

    # --- save / load settings -------------------------------------------
    with st.expander("🗂️ Save or load editing settings"):
        st.download_button("💾 Save settings (.json)", data=json.dumps(params, indent=2),
                           file_name="nexora_edit_settings.json", mime="application/json", key="ps_dl_json")
        st.file_uploader("Load settings (.json)", type=["json"], key="ps_json", on_change=_load_json)
        if ss.pop("ps_json_error", False):
            st.warning("That file is not a valid NEXORA settings file.")


def render(viewer_builder=None, load_image=None, enhanced_result=None):
    """Draws the whole Pro Edit Studio tab. Call it inside `with tab_studio:`."""
    ss = st.session_state
    st.markdown(HEADER_HTML, unsafe_allow_html=True)

    options = ["Upload a photo"]
    if enhanced_result is not None:
        options.append("Use my enhanced photo")
    if ss.get("ps_source") not in options:
        ss["ps_source"] = options[0]
    choice = st.radio("Photo to edit", options, horizontal=True, key="ps_source")

    if choice == options[0]:
        up = st.file_uploader("Upload a photo to edit", type=config.ALLOWED_TYPES, key="ps_upload")
        if up is None:
            if ss.get("ps_src_id"):
                _clear_source()
        else:
            sig = f"up:{up.name}:{up.size}"
            if sig != ss.get("ps_src_id"):
                try:
                    img = load_image(up) if load_image else Image.open(up).convert("RGB")
                    _set_source(img, up.name, sig)
                except Exception:
                    st.error("Could not read this image. Please try another file.")
                    _clear_source()
    else:
        img = enhanced_result["after"]
        sig = f"enh:{enhanced_result.get('name')}:{img.size}:{enhanced_result.get('secs')}"
        if sig != ss.get("ps_src_id"):
            _set_source(img, enhanced_result.get("name") or "enhanced.jpg", sig)

    if ss.get("ps_prev_arr") is None:
        st.info("👆 Upload a photo to start editing. Tip: you can also enhance a photo in the Enhance tab "
                "first, then choose “Use my enhanced photo” here to fine-tune it by hand.")
        return
    _studio(viewer_builder)
