"""
NEXORA Smart Image Lab - enhancement_engine.py
Photo analysis + powerful enhancement (OpenCV):
denoise, sharpen, contrast, highlights, color, face care, 4K upscaling.

Used by app.py:
    analyze_image(img)  -> dict   (what the photo needs + quality score)
    enhance_image(...)  -> (PIL.Image, report dict)
"""
import math

import cv2
import numpy as np
from PIL import Image

import config

# ----------------------------------------------------------------------
# Conversion helpers
# ----------------------------------------------------------------------
def _pil_to_cv(img: Image.Image) -> np.ndarray:
    """PIL (RGB) -> OpenCV (BGR)."""
    return np.array(img.convert("RGB"))[:, :, ::-1].copy()


def _cv_to_pil(bgr: np.ndarray) -> Image.Image:
    """OpenCV (BGR) -> PIL (RGB)."""
    return Image.fromarray(np.clip(bgr, 0, 255).astype(np.uint8)[:, :, ::-1])


def _blend(a, b, alpha):
    """Mix two images: alpha=0 -> a, alpha=1 -> b."""
    alpha = float(np.clip(alpha, 0.0, 1.0))
    return cv2.addWeighted(a, 1.0 - alpha, b, alpha, 0)


# ----------------------------------------------------------------------
# Basic building blocks
# ----------------------------------------------------------------------
def _denoise(img, s):
    """Remove noise. s = 0..1 (0 = off). Uses a faster setting on big photos."""
    if s <= 0.02:
        return img
    h = 3 + 9 * s
    big = img.shape[0] * img.shape[1] > 2_500_000
    template, search = (5, 11) if big else (7, 15)
    return cv2.fastNlMeansDenoisingColored(img, None, h, h, template, search)


def _unsharp(img, amount, radius=1.2):
    """Sharpen using unsharp masking."""
    if amount <= 0:
        return img
    blur = cv2.GaussianBlur(img, (0, 0), radius)
    return cv2.addWeighted(img, 1.0 + amount, blur, -amount, 0)


def _clahe(img, clip=2.0, grid=8):
    """Local contrast boost on the lightness channel only (keeps colors natural)."""
    if clip <= 0:
        return img
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def _auto_contrast(img, low=1, high=99):
    """Stretch the lightness range so dull/faded photos get full contrast."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    lo, hi = np.percentile(l, (low, high))
    if hi - lo < 10:
        return img
    l = np.clip((l.astype(np.float32) - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def _auto_brightness(img, target=120):
    """Brighten dark photos / tone down very bright ones using gamma."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mean = float(np.clip(gray.mean(), 20, 235))
    gamma = np.log(target / 255.0) / np.log(mean / 255.0)
    gamma = float(np.clip(gamma, 0.62, 1.45))
    if abs(gamma - 1.0) < 0.05:
        return img
    lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(img, lut)


def _saturation(img, factor):
    """Make colors richer (factor > 1) or softer (factor < 1)."""
    if abs(factor - 1.0) < 0.02:
        return img
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * factor, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def _vibrance(img, amount):
    """Boost dull colors more than colors that are already strong (looks natural)."""
    if amount <= 0:
        return img
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    sat = hsv[:, :, 1] / 255.0
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * (1.0 + amount * (1.0 - sat)), 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def _gray_world(img, amount=1.0):
    """Fix color casts (yellow/blue tint, common in old photos)."""
    f = img.astype(np.float32)
    means = f.reshape(-1, 3).mean(axis=0)
    gray = means.mean()
    gains = gray / np.maximum(means, 1.0)
    corrected = np.clip(f * gains, 0, 255).astype(np.uint8)
    return _blend(img, corrected, amount)


def _remove_specks(img, amount=0.6):
    """Reduce small scratches and dust spots with a median filter."""
    return _blend(img, cv2.medianBlur(img, 3), amount)


def _shadows_highlights(img, shadow=0.3, highlight=0.3):
    """Lift dark areas and recover bright areas so more detail is visible."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l = lab[:, :, 0].astype(np.float32) / 255.0
    l = l + shadow * 0.35 * (1.0 - l) ** 2      # brighten shadows
    l = l - highlight * 0.25 * l ** 3           # pull back blown highlights
    lab[:, :, 0] = (np.clip(l, 0, 1) * 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def _smart_sharpen(img, need, s):
    """Sharpen more when the photo is blurry, less when it is already sharp."""
    img = _unsharp(img, 0.4 + 1.2 * need + 0.3 * s, 1.6)   # bigger edges
    img = _unsharp(img, 0.2 + 0.7 * need, 0.7)             # fine detail
    return img


# ----------------------------------------------------------------------
# Face detection / enhancement
# ----------------------------------------------------------------------
_face_cascade = None


def _get_face_cascade():
    global _face_cascade
    if _face_cascade is None:
        try:
            path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            cascade = cv2.CascadeClassifier(path)
            _face_cascade = cascade if not cascade.empty() else False
        except Exception:
            _face_cascade = False   # face detection unavailable, skip it
    return _face_cascade


def _detect_faces(img):
    """Return a list of (x, y, w, h) in the image's own coordinates."""
    cascade = _get_face_cascade()
    if not cascade:
        return []
    h, w = img.shape[:2]
    ratio = 700.0 / max(h, w)
    small = cv2.resize(img, None, fx=ratio, fy=ratio) if ratio < 1 else img
    ratio = min(ratio, 1.0)
    gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
    faces = cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5,
        minSize=(max(40, int(w * ratio * 0.05)),) * 2,
    )
    return [(int(x / ratio), int(y / ratio), int(fw / ratio), int(fh / ratio))
            for (x, y, fw, fh) in faces]


def _enhance_faces(img, faces, smooth=0.08, sharp=0.4):
    """
    Very light skin cleanup + detail sharpening inside detected faces.
    The real face and skin texture are kept (no face replacement).
    Edges are feathered so there is no visible box around the face.
    Returns (image, number_of_faces).
    """
    if not faces:
        return img, 0

    out = img.copy()
    H, W = img.shape[:2]

    for (x, y, w, h) in faces:
        pad = int(0.12 * max(w, h))
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
        roi = out[y0:y1, x0:x1]
        if roi.size == 0:
            continue

        d = max(5, int(0.03 * max(w, h)) | 1)
        smoothed = cv2.bilateralFilter(roi, d, 40, 40)
        enhanced = _blend(roi, smoothed, smooth)
        enhanced = _unsharp(enhanced, sharp, radius=1.0)

        mask = np.zeros(roi.shape[:2], dtype=np.float32)
        cv2.ellipse(
            mask,
            ((x1 - x0) // 2, (y1 - y0) // 2),
            (max(1, int((x1 - x0) * 0.46)), max(1, int((y1 - y0) * 0.48))),
            0, 0, 360, 1.0, -1,
        )
        k = max(3, (int(0.15 * max(w, h)) | 1))
        mask = cv2.GaussianBlur(mask, (k, k), 0)[:, :, None]

        blended = roi.astype(np.float32) * (1 - mask) + enhanced.astype(np.float32) * mask
        out[y0:y1, x0:x1] = np.clip(blended, 0, 255).astype(np.uint8)

    return out, len(faces)


def _skin_mask(bgr):
    """Soft 0..1 mask of skin-colored areas (works for any face angle)."""
    h, w = bgr.shape[:2]
    r = 640.0 / max(h, w)
    small = cv2.resize(bgr, None, fx=r, fy=r, interpolation=cv2.INTER_AREA) if r < 1 else bgr
    Y, Cr, Cb = cv2.split(cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb))
    m = ((Cr >= 134) & (Cr <= 176) & (Cb >= 80) & (Cb <= 126) & (Y >= 85)).astype(np.uint8) * 255
    k = max(3, int(0.006 * max(small.shape[:2])) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k * 3 | 1, k * 3 | 1), np.uint8))
    # keep only big skin areas (faces, necks), drop small specks
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros_like(m)
    min_area = 0.004 * small.shape[0] * small.shape[1]
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            keep[labels == i] = 255
    sigma = max(2.0, 0.012 * max(small.shape[:2]))
    soft = cv2.GaussianBlur(keep.astype(np.float32) / 255.0, (0, 0), sigma)
    if soft.shape[:2] != (h, w):
        soft = cv2.resize(soft, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(soft, 0.0, 1.0)


def _face_glow(img, amount, faces):
    """
    Make faces brighter and cleaner while keeping the real face and the
    natural skin tone: only the lightness is lifted, colors are not changed.
    """
    amount = float(np.clip(amount, 0.0, 1.0))
    if amount <= 0.01:
        return img
    H, W = img.shape[:2]
    mask = _skin_mask(img)

    if faces:
        region = np.zeros((H, W), np.float32)
        for (x, y, w, h) in faces:
            cx, cy = x + w / 2.0, y + h * 0.85
            cv2.ellipse(region, (int(cx), int(cy)), (int(w * 0.95), int(h * 1.45)),
                        0, 0, 360, 1.0, -1)
        k = max(3, int(0.12 * max(w, h)) | 1)
        region = cv2.GaussianBlur(region, (k, k), 0)
        mask = mask * region
        strength = 1.0
    else:
        strength = 0.8          # no face box found: rely on skin color only

    if float(mask.max()) < 0.05:
        return img

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0].astype(np.float32)
    t = np.clip(L / 255.0, 0.0, 1.0)
    knee = np.clip((0.97 - t) / 0.20, 0.0, 1.0)            # no extra lift on very bright skin
    lift = 20.0 * amount * strength * np.sqrt(np.clip(4.0 * t * (1.0 - t), 0.0, 1.0)) * knee
    L = L + mask * lift
    lab[:, :, 0] = np.clip(L, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


# ----------------------------------------------------------------------
# PHOTO ANALYSIS: what does this photo need?
# ----------------------------------------------------------------------
def _noise_sigma(gray):
    """Estimate noise level (Immerkaer method). ~1-2 clean, 5+ very noisy."""
    h, w = gray.shape
    s = 640
    y0, x0 = max(0, h // 2 - s // 2), max(0, w // 2 - s // 2)
    g = gray[y0:y0 + s, x0:x0 + s].astype(np.float64)
    hh, ww = g.shape
    if hh < 8 or ww < 8:
        return 0.0
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    conv = cv2.filter2D(g, -1, kernel)
    sigma = np.sum(np.abs(conv[1:-1, 1:-1])) * math.sqrt(0.5 * math.pi)
    return float(sigma / (6.0 * (ww - 2) * (hh - 2)))


def analyze_image(img):
    """
    Look at a photo and report its quality and what it needs.
    Returns a dict with: score (0-100), chips, suggestions, recommended settings.
    """
    bgr = _pil_to_cv(img)
    h, w = bgr.shape[:2]
    mp = w * h / 1e6

    r = 800.0 / max(h, w)
    small = cv2.resize(bgr, None, fx=r, fy=r, interpolation=cv2.INTER_AREA) if r < 1 else bgr
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    L = lab[:, :, 0]

    sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    blur_need = float(np.clip((250.0 - sharp) / 250.0, 0.0, 1.0))
    noise = _noise_sigma(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))

    brightness = float(L.mean())
    p1, p99 = np.percentile(L, (1, 99))
    contrast_range = float(p99 - p1)
    clip_hi = float((L >= 250).mean() * 100)
    clip_lo = float((L <= 6).mean() * 100)
    saturation = float(hsv[:, :, 1].mean())
    cast_strength = float(math.hypot(lab[:, :, 1].mean() - 128, lab[:, :, 2].mean() - 128))
    mono = saturation < 14 and cast_strength < 7

    faces = _detect_faces(small)
    face_ratio = max([fh / small.shape[0] for (_, _, _, fh) in faces], default=0.0)
    skin_ratio = float((_skin_mask(small) > 0.5).mean())
    portrait = bool(faces) or skin_ratio > 0.10

    # --- flags -------------------------------------------------------
    blurry = sharp < 150
    very_blurry = sharp < 60
    noisy = noise > 4.0
    dark = brightness < 95
    bright = brightness > 170
    low_contrast = contrast_range < 150
    blown = clip_hi > 3.0
    dull = (not mono) and saturation < 60
    cast = (not mono) and cast_strength > 18 and not portrait
    low_res = mp < 1.5

    # --- quality score (0-100) --------------------------------------
    pts = 30 * np.clip(sharp / 300.0, 0, 1)
    pts += 15 * np.clip(1 - (noise - 1.5) / 6.0, 0, 1)
    pts += 20 * np.clip(1 - abs(brightness - 125) / 90.0, 0, 1) - min(6.0, clip_hi)
    pts += 15 * np.clip(contrast_range / 200.0, 0, 1)
    pts += (8 if mono else 10 * np.clip(saturation / 90.0, 0, 1))
    pts += 10 * np.clip(mp / 2.0, 0, 1)
    score = int(np.clip(round(pts), 5, 99))

    # --- chips (short status labels) ---------------------------------
    def level(bad, warn):
        return "bad" if bad else ("warn" if warn else "good")

    chips = [
        ("Sharpness", "Blurry" if very_blurry else "Soft" if blurry else "Sharp",
         level(very_blurry, blurry)),
        ("Noise", "Noisy" if noise > 6 else "Some grain" if noisy else "Clean",
         level(noise > 6, noisy)),
        ("Brightness", "Too dark" if brightness < 80 else "Dim" if dark else
         "Too bright" if brightness > 185 else "Bright" if bright else "Balanced",
         level(brightness < 80 or brightness > 185, dark or bright)),
        ("Contrast", "Flat" if contrast_range < 110 else "Low" if low_contrast else "Strong",
         level(contrast_range < 110, low_contrast)),
        ("Colors", "Black & white" if mono else "Dull" if saturation < 35 else
         "Muted" if dull else "Rich", "good" if mono else level(saturation < 35, dull)),
        ("Resolution", f"{w}×{h}", level(mp < 0.5, low_res)),
    ]

    # --- suggestions ---------------------------------------------------
    sug = []
    if blurry:
        sug.append(("🔍", "Needs sharpening",
                    "The photo is soft. NEXORA will recover edges and fine detail."))
    if noisy:
        sug.append(("🔇", "Needs noise reduction",
                    "Grain or noise was found. It will be cleaned before sharpening."))
    if dark:
        sug.append(("🌙", "Needs brightening",
                    "The photo is dark. Shadows will be lifted to reveal hidden detail."))
    if bright:
        sug.append(("☀️", "Too bright",
                    "The photo is very bright. Tones will be balanced."))
    if blown:
        sug.append(("💡", "Bright areas are clipped",
                    "Some highlights are pure white. Highlight boost is lowered to protect them."))
    if low_contrast:
        sug.append(("🎚️", "Needs more contrast",
                    "The photo looks flat. Local contrast will make it pop."))
    if dull:
        sug.append(("🎨", "Needs richer colors",
                    "Colors look dull. Vibrance and saturation will be boosted."))
    if cast:
        sug.append(("🌈", "Color tint found",
                    "A color cast (yellow/blue tint) will be corrected."))
    if portrait:
        who = (f"{len(faces)} face{'s' if len(faces) > 1 else ''} detected" if faces
               else "Portrait detected")
        sug.append(("🙂", who,
                    "The real face stays natural. It gets brighter, cleaner and sharper detail."))
    sug.append(("📐", "Upscale to 4K for zoom clarity",
                f"Now {w}×{h}px ({mp:.1f} MP). 4K Ultra HD stays clear when you zoom in."))
    if len(sug) == 1:
        sug.insert(0, ("✅", "Photo is in good shape",
                       "Smart Auto will still add clarity, highlights and richer colors."))

    # --- recommended settings -----------------------------------------
    severity = max(blur_need, float(np.clip((noise - 2) / 6, 0, 1)),
                   0.6 if (dark or bright) else 0.0, 0.5 if low_contrast else 0.0)
    recommended = {
        "mode": config.SMART_MODE,
        "strength": int(np.clip(45 + 45 * severity, 40, 90)),
        "size": "4K Ultra HD" if max(w, h) < 2400 else "Original size",
        "faces": portrait,
        "face_glow": 55 if portrait else 0,
        "highlights": 25 if blown else (65 if dark else 50),
        "vividness": 72 if dull else (35 if saturation > 120 else 52),
        "clarity": int(np.clip(55 + 30 * blur_need, 55, 90)),
    }

    return {
        "width": w, "height": h, "mp": mp,
        "sharp": sharp, "blur_need": blur_need, "noise": noise,
        "brightness": brightness, "contrast_range": contrast_range,
        "clip_hi": clip_hi, "clip_lo": clip_lo,
        "saturation": saturation, "cast_strength": cast_strength, "mono": mono,
        "faces": len(faces), "face_ratio": face_ratio,
        "skin_ratio": skin_ratio, "portrait": portrait,
        "blurry": blurry, "noisy": noisy, "dark": dark, "bright": bright,
        "low_contrast": low_contrast, "blown": blown, "dull": dull,
        "cast": cast, "low_res": low_res,
        "score": score, "chips": chips, "suggestions": sug,
        "recommended": recommended,
    }


# ----------------------------------------------------------------------
# Upscaling and the final "ultra detail" pass
# ----------------------------------------------------------------------
def _upscale_classic(img, scale):
    """Enlarge in gentle steps (max 2x each) with light sharpening between steps."""
    factor = float(scale)
    cur = img
    while factor > 1.001:
        step = min(factor, 2.0)
        nw = int(round(cur.shape[1] * step))
        nh = int(round(cur.shape[0] * step))
        cur = cv2.resize(cur, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
        cur = _unsharp(cur, 0.3, 1.0)
        factor /= step
    return cur


def _finish(bgr, scale, clarity, highlights, vividness, skin=None):
    """
    Final pass at output size: multi-scale detail (clarity), highlight boost,
    vibrance. Works on the lightness channel only, so no color halos.
    `skin` (0..1 mask) makes skin gentler: less sharpening, no extra color.
    """
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0].astype(np.float32)
    k = math.sqrt(max(float(scale), 1.0))
    c = float(np.clip(clarity, 0, 100)) / 100.0

    if c > 0.01:
        b1 = cv2.GaussianBlur(L, (0, 0), 0.9 * k)
        b2 = cv2.GaussianBlur(L, (0, 0), 2.2 * k)
        b3 = cv2.GaussianBlur(L, (0, 0), 6.0 * k)
        detail = (0.85 * c) * (L - b1) + (0.55 * c) * (b1 - b2) + (0.30 * c) * (b2 - b3)
        if skin is not None:
            detail = detail * (1.0 - 0.6 * skin)       # keep real skin texture natural
        out = L + detail
        # halo limiter: never overshoot the local neighbourhood by much
        ker = np.ones((3, 3), np.uint8)
        lo = cv2.erode(L, ker) - 10.0
        hi = cv2.dilate(L, ker) + 10.0
        L = np.minimum(np.maximum(out, lo), hi)
        del b1, b2, b3, out, lo, hi

    hl = float(np.clip(highlights, 0, 100)) / 100.0
    if hl > 0.01:
        t = np.clip(L / 255.0, 0.0, 1.0)
        L = L + 255.0 * hl * 0.16 * 4.0 * t * t * (1.0 - t)   # lifts bright tones, keeps whites safe

    lab[:, :, 0] = np.clip(L, 0, 255).astype(np.uint8)
    res = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    v = float(np.clip(vividness, 0, 100)) / 100.0
    colored = _saturation(_vibrance(res, 0.8 * v), 1.0 + 0.16 * v)
    if skin is not None:
        m = (0.85 * skin)[:, :, None]                   # skin keeps its natural color
        colored = np.clip(colored.astype(np.float32) * (1 - m) + res.astype(np.float32) * m,
                          0, 255).astype(np.uint8)
    return colored


# ----------------------------------------------------------------------
# Modes (names must match config.MODES)
# ----------------------------------------------------------------------
def _mode_smart(img, s, info):
    """Adaptive mode: fixes only what the analysis found."""
    noise_need = float(np.clip((info["noise"] - 2.0) / 6.0, 0, 1))
    img = _denoise(img, noise_need * (0.5 + 0.5 * s))
    if info["cast"]:
        img = _gray_world(img, 0.35 + 0.4 * s)
    if info["low_contrast"]:
        img = _auto_contrast(img)
    img = _auto_brightness(img)
    img = _shadows_highlights(img, 0.2 + 0.4 * s, (0.15 + 0.3 * s) if info["blown"] else 0.08)
    img = _clahe(img, 1.0 + 1.5 * s)
    img = _vibrance(img, 0.2 + 0.35 * s)
    img = _saturation(img, 1.03 + 0.1 * s)
    return _smart_sharpen(img, info["blur_need"], s)


def _mode_auto(img, s):
    need = _blur_need_quick(img)
    img = _denoise(img, 0.3 * s)
    img = _auto_contrast(img)
    img = _auto_brightness(img)
    img = _shadows_highlights(img, 0.25 + 0.35 * s, 0.2 + 0.3 * s)
    img = _clahe(img, 1.2 + 1.5 * s)
    img = _vibrance(img, 0.3 + 0.4 * s)
    img = _saturation(img, 1.06 + 0.12 * s)
    return _smart_sharpen(img, need, s)


def _mode_sharpen(img, s):
    img = _denoise(img, 0.2 * s)
    img = _unsharp(img, 0.5 + 1.3 * s, 1.5)
    img = _unsharp(img, 0.25 + 0.5 * s, 0.6)
    return _clahe(img, 0.8 + 0.8 * s)


def _mode_denoise(img, s):
    img = _denoise(img, 0.4 + 0.6 * s)
    img = _auto_brightness(img)
    return _unsharp(img, 0.25 + 0.3 * s, 1.0)


def _mode_old_photo(img, s):
    img = _remove_specks(img, 0.4 + 0.5 * s)
    img = _denoise(img, 0.6 * s)
    img = _gray_world(img, 0.5 + 0.4 * s)
    img = _auto_contrast(img, 0.5, 99.5)
    img = _auto_brightness(img)
    img = _clahe(img, 1.5 + 1.5 * s)
    return _unsharp(img, 0.5 + 0.9 * s, 1.3)


def _mode_portrait(img, s):
    img = _denoise(img, 0.25 * s)
    img = _auto_contrast(img)
    img = _auto_brightness(img)
    img = _clahe(img, 0.8 + 0.8 * s)
    img = _saturation(img, 1.0 + 0.1 * s)
    return _unsharp(img, 0.25 + 0.45 * s, 1.2)


def _mode_colorful(img, s):
    img = _denoise(img, 0.2 * s)
    img = _auto_contrast(img)
    img = _clahe(img, 1.0 + 1.0 * s)
    img = _saturation(img, 1.15 + 0.6 * s)
    return _unsharp(img, 0.35 + 0.5 * s, 1.2)


def _blur_need_quick(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    r = 800.0 / max(h, w)
    if r < 1:
        gray = cv2.resize(gray, None, fx=r, fy=r, interpolation=cv2.INTER_AREA)
    return float(np.clip((250.0 - cv2.Laplacian(gray, cv2.CV_64F).var()) / 250.0, 0.0, 1.0))


_MODE_FUNCTIONS = {
    "Auto Enhance": _mode_auto,
    "Sharpen (Blurry photo)": _mode_sharpen,
    "Denoise (Noisy photo)": _mode_denoise,
    "Old Photo Restore": _mode_old_photo,
    "Portrait Boost": _mode_portrait,
    "Colorful Pop": _mode_colorful,
}


# ----------------------------------------------------------------------
# Main function
# ----------------------------------------------------------------------
def enhance_image(img, mode=None, strength=60, scale=1.0, face_fix=True,
                  highlights=50, vividness=50, clarity=60, face_glow=40,
                  info=None, upscaler=None):
    """
    img        : PIL image (RGB)
    mode       : a name from config.MODES (default: Smart Auto)
    strength   : 0..100
    scale      : output scale (1.0 = same size, 2.0 = double, ...)
    face_fix   : True = also improve detected faces
    face_glow  : 0..100 face brightness (natural skin tone is kept)
    highlights : 0..100 highlight boost
    vividness  : 0..100 color richness
    clarity    : 0..100 fine-detail / zoom clarity
    info       : result of analyze_image(img) (computed here if missing)
    upscaler   : optional AI function  f(bgr, scale) -> bgr
    returns    : (enhanced PIL image, report dict)
    """
    mode = mode or config.SMART_MODE
    s = float(np.clip(strength, 0, 100)) / 100.0
    bgr = _pil_to_cv(img)

    smart = (mode == config.SMART_MODE)
    if smart and info is None:
        info = analyze_image(img)

    # 1) Fix the photo at its own size (fast)
    if smart:
        bgr = _mode_smart(bgr, s, info)
        clarity = clarity * (0.55 + 0.45 * info["blur_need"] + 0.15)
    else:
        bgr = _MODE_FUNCTIONS.get(mode, _mode_auto)(bgr, s)

    # 2) Faces: keep the real face, add light cleanup, detail and brightness
    faces_found = 0
    if face_fix or mode == "Portrait Boost":
        faces = _detect_faces(bgr)
        smooth = (0.10 + 0.2 * s) if mode == "Portrait Boost" else (0.04 + 0.08 * s)
        bgr, faces_found = _enhance_faces(bgr, faces, smooth=smooth, sharp=0.3 + 0.4 * s)
        bgr = _face_glow(bgr, face_glow / 100.0, faces)

    # 3) Upscale (AI if available, otherwise classic)
    ai_used, ai_error = False, None
    if scale > 1.001:
        if upscaler is not None:
            try:
                bgr = upscaler(bgr, float(scale))
                ai_used = True
            except Exception as e:           # fall back to the classic upscaler
                ai_error = str(e)
                bgr = _upscale_classic(bgr, scale)
        else:
            bgr = _upscale_classic(bgr, scale)

    # 4) Final ultra-detail pass at output size
    skin = _skin_mask(bgr) if (face_fix or mode == "Portrait Boost") else None
    bgr = _finish(bgr, scale, clarity, highlights, vividness, skin)

    out = _cv_to_pil(bgr)
    report = {"mode": mode, "ai_used": ai_used, "ai_error": ai_error,
              "faces": faces_found, "size": out.size}
    return out, report