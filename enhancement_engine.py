
"""
NEXORA Smart Image Lab - enhancement_engine.py

Photo analysis + image enhancement:
- Automatic photo analysis and quality score
- Noise reduction and sharpening
- Brightness, contrast and color correction
- Natural face care (preserves original facial features)
- AI upscaling with classic OpenCV fallback
- Output-size protection (maximum 4K on longest side)

Used by app.py:
    analyze_image(img) -> dict
    enhance_image(...) -> (PIL.Image, report dict)
"""

import math

import cv2
import numpy as np
from PIL import Image

import config


# ============================================================
# IMAGE CONVERSION
# ============================================================

def _pil_to_cv(img):
    """PIL RGB to OpenCV BGR."""
    return np.array(img.convert("RGB"))[:, :, ::-1].copy()


def _cv_to_pil(bgr):
    """OpenCV BGR to PIL RGB."""
    bgr = np.clip(bgr, 0, 255).astype(np.uint8)
    return Image.fromarray(bgr[:, :, ::-1])


def _blend(a, b, alpha):
    alpha = float(np.clip(alpha, 0.0, 1.0))
    return cv2.addWeighted(a, 1.0 - alpha, b, alpha, 0)


# ============================================================
# BASIC ENHANCEMENT FUNCTIONS
# ============================================================

def _denoise(img, strength):
    """Remove image noise while preserving details."""
    if strength <= 0.02:
        return img

    h = 3 + 9 * strength
    big = img.shape[0] * img.shape[1] > 2_500_000

    template, search = (5, 11) if big else (7, 15)

    return cv2.fastNlMeansDenoisingColored(
        img, None, h, h, template, search
    )


def _unsharp(img, amount, radius=1.2):
    """Sharpen using unsharp masking."""
    if amount <= 0:
        return img

    blurred = cv2.GaussianBlur(img, (0, 0), radius)

    return cv2.addWeighted(
        img, 1.0 + amount,
        blurred, -amount,
        0
    )


def _clahe(img, clip=2.0, grid=8):
    """Improve local contrast without strongly changing colors."""
    if clip <= 0:
        return img

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=clip,
        tileGridSize=(grid, grid)
    )

    l = clahe.apply(l)

    return cv2.cvtColor(
        cv2.merge((l, a, b)),
        cv2.COLOR_LAB2BGR
    )


def _auto_contrast(img, low=1, high=99):
    """Improve faded or flat photos."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    lo, hi = np.percentile(l, (low, high))

    if hi - lo < 10:
        return img

    l = np.clip(
        (l.astype(np.float32) - lo) * 255.0 / (hi - lo),
        0, 255
    ).astype(np.uint8)

    return cv2.cvtColor(
        cv2.merge((l, a, b)),
        cv2.COLOR_LAB2BGR
    )


def _auto_brightness(img, target=120):
    """Adjust brightness using gamma correction."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    mean = float(np.clip(gray.mean(), 20, 235))

    gamma = np.log(target / 255.0) / np.log(mean / 255.0)
    gamma = float(np.clip(gamma, 0.62, 1.45))

    if abs(gamma - 1.0) < 0.05:
        return img

    lut = np.array([
        ((i / 255.0) ** gamma) * 255
        for i in range(256)
    ], dtype=np.uint8)

    return cv2.LUT(img, lut)


def _saturation(img, factor):
    """Adjust color saturation."""
    if abs(factor - 1.0) < 0.02:
        return img

    hsv = cv2.cvtColor(
        img, cv2.COLOR_BGR2HSV
    ).astype(np.float32)

    hsv[:, :, 1] = np.clip(
        hsv[:, :, 1] * factor, 0, 255
    )

    return cv2.cvtColor(
        hsv.astype(np.uint8),
        cv2.COLOR_HSV2BGR
    )


def _vibrance(img, amount):
    """Increase weaker colors more than already strong colors."""
    if amount <= 0:
        return img

    hsv = cv2.cvtColor(
        img, cv2.COLOR_BGR2HSV
    ).astype(np.float32)

    saturation = hsv[:, :, 1] / 255.0

    hsv[:, :, 1] = np.clip(
        hsv[:, :, 1] * (
            1.0 + amount * (1.0 - saturation)
        ),
        0, 255
    )

    return cv2.cvtColor(
        hsv.astype(np.uint8),
        cv2.COLOR_HSV2BGR
    )


def _gray_world(img, amount=1.0):
    """Correct unwanted color casts."""
    f = img.astype(np.float32)

    means = f.reshape(-1, 3).mean(axis=0)
    gray = means.mean()

    gains = gray / np.maximum(means, 1.0)

    corrected = np.clip(
        f * gains, 0, 255
    ).astype(np.uint8)

    return _blend(img, corrected, amount)


def _remove_specks(img, amount=0.6):
    """Reduce small dust spots and scratches."""
    filtered = cv2.medianBlur(img, 3)
    return _blend(img, filtered, amount)


def _shadows_highlights(img, shadow=0.3, highlight=0.3):
    """Lift shadows and protect bright areas."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)

    l = lab[:, :, 0].astype(np.float32) / 255.0

    l = l + shadow * 0.35 * (1.0 - l) ** 2
    l = l - highlight * 0.25 * l ** 3

    lab[:, :, 0] = (
        np.clip(l, 0, 1) * 255
    ).astype(np.uint8)

    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def _smart_sharpen(img, need, strength):
    """Gentle sharpening to avoid artificial skin texture."""
    amount = float(np.clip(
        0.10 + 0.22 * need + 0.08 * strength,
        0.10, 0.35
    ))

    return _unsharp(img, amount, 1.4)


# ============================================================
# FACE DETECTION AND NATURAL FACE CARE
# ============================================================

_face_cascade = None


def _get_face_cascade():
    global _face_cascade

    if _face_cascade is None:
        try:
            path = (
                cv2.data.haarcascades
                + "haarcascade_frontalface_default.xml"
            )

            cascade = cv2.CascadeClassifier(path)

            _face_cascade = (
                cascade if not cascade.empty() else False
            )

        except Exception:
            _face_cascade = False

    return _face_cascade


def _detect_faces(img):
    """Detect faces and return coordinates in original image size."""
    cascade = _get_face_cascade()

    if cascade is False:
        return []

    h, w = img.shape[:2]

    ratio = min(700.0 / max(h, w), 1.0)

    if ratio < 1.0:
        small = cv2.resize(
            img,
            None,
            fx=ratio,
            fy=ratio,
            interpolation=cv2.INTER_AREA
        )
    else:
        small = img

    gray = cv2.cvtColor(
        small, cv2.COLOR_BGR2GRAY
    )

    gray = cv2.equalizeHist(gray)

    min_face = max(30, int(min(small.shape[:2]) * 0.05))

    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(min_face, min_face)
    )

    return [
        (
            int(x / ratio),
            int(y / ratio),
            int(fw / ratio),
            int(fh / ratio)
        )
        for x, y, fw, fh in faces
    ]


def _enhance_faces(img, faces, smooth=0.06, sharp=0.0):
    """
    Very gentle face cleanup.

    Does not replace, reshape, relight or redesign faces.
    Keeps original facial features and skin texture.
    """
    if not faces:
        return img, 0

    out = img.copy()
    H, W = img.shape[:2]
    processed = 0

    for x, y, w, h in faces:

        pad = int(0.12 * max(w, h))

        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(W, x + w + pad)
        y1 = min(H, y + h + pad)

        roi = out[y0:y1, x0:x1]

        if roi.size == 0:
            continue

        diameter = max(
            5,
            int(0.03 * max(w, h)) | 1
        )

        smoothed = cv2.bilateralFilter(
            roi, diameter, 40, 40
        )

        enhanced = _blend(
            roi, smoothed, smooth
        )

        if sharp > 0:
            enhanced = _unsharp(
                enhanced, sharp, radius=1.0
            )

        mask = np.zeros(
            roi.shape[:2],
            dtype=np.float32
        )

        cv2.ellipse(
            mask,
            (
                (x1 - x0) // 2,
                (y1 - y0) // 2
            ),
            (
                max(1, int((x1 - x0) * 0.46)),
                max(1, int((y1 - y0) * 0.48))
            ),
            0, 0, 360, 1.0, -1
        )

        kernel = max(
            3,
            int(0.15 * max(w, h)) | 1
        )

        mask = cv2.GaussianBlur(
            mask, (kernel, kernel), 0
        )[:, :, None]

        blended = (
            roi.astype(np.float32) * (1.0 - mask)
            + enhanced.astype(np.float32) * mask
        )

        out[y0:y1, x0:x1] = np.clip(
            blended, 0, 255
        ).astype(np.uint8)

        processed += 1

    return out, processed


def _skin_mask(bgr):
    """
    Create a soft skin mask.

    Used only to reduce excessive sharpening and color changes
    in skin areas. It does not modify facial geometry.
    """
    h, w = bgr.shape[:2]

    ratio = min(640.0 / max(h, w), 1.0)

    if ratio < 1.0:
        small = cv2.resize(
            bgr,
            None,
            fx=ratio,
            fy=ratio,
            interpolation=cv2.INTER_AREA
        )
    else:
        small = bgr

    Y, Cr, Cb = cv2.split(
        cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb)
    )

    mask = (
        (Cr >= 134)
        & (Cr <= 176)
        & (Cb >= 80)
        & (Cb <= 126)
        & (Y >= 85)
    ).astype(np.uint8) * 255

    k = max(
        3,
        int(0.006 * max(small.shape[:2])) | 1
    )

    kernel = np.ones((k, k), np.uint8)

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, kernel
    )

    close_kernel = np.ones(
        (k * 3 | 1, k * 3 | 1),
        np.uint8
    )

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, close_kernel
    )

    count, labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            mask, connectivity=8
        )
    )

    keep = np.zeros_like(mask)

    min_area = (
        0.004 * small.shape[0] * small.shape[1]
    )

    for i in range(1, count):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            keep[labels == i] = 255

    sigma = max(
        2.0,
        0.012 * max(small.shape[:2])
    )

    soft = cv2.GaussianBlur(
        keep.astype(np.float32) / 255.0,
        (0, 0),
        sigma
    )

    if soft.shape[:2] != (h, w):
        soft = cv2.resize(
            soft,
            (w, h),
            interpolation=cv2.INTER_LINEAR
        )

    return np.clip(soft, 0.0, 1.0)


# ============================================================
# PHOTO ANALYSIS
# ============================================================

def _noise_sigma(gray):
    """Estimate image noise."""
    h, w = gray.shape

    size = 640

    y0 = max(0, h // 2 - size // 2)
    x0 = max(0, w // 2 - size // 2)

    g = gray[
        y0:y0 + size,
        x0:x0 + size
    ].astype(np.float64)

    hh, ww = g.shape

    if hh < 8 or ww < 8:
        return 0.0

    kernel = np.array([
        [1, -2, 1],
        [-2, 4, -2],
        [1, -2, 1]
    ], dtype=np.float64)

    conv = cv2.filter2D(g, -1, kernel)

    sigma = (
        np.sum(np.abs(conv[1:-1, 1:-1]))
        * math.sqrt(0.5 * math.pi)
    )

    return float(
        sigma / (6.0 * (ww - 2) * (hh - 2))
    )


def analyze_image(img):
    """
    Analyze an image and return:
    quality score, photo conditions, suggestions and recommendations.
    """
    bgr = _pil_to_cv(img)

    h, w = bgr.shape[:2]
    mp = w * h / 1e6

    ratio = min(800.0 / max(h, w), 1.0)

    if ratio < 1.0:
        small = cv2.resize(
            bgr,
            None,
            fx=ratio,
            fy=ratio,
            interpolation=cv2.INTER_AREA
        )
    else:
        small = bgr

    gray = cv2.cvtColor(
        small, cv2.COLOR_BGR2GRAY
    )

    lab = cv2.cvtColor(
        small, cv2.COLOR_BGR2LAB
    )

    hsv = cv2.cvtColor(
        small, cv2.COLOR_BGR2HSV
    )

    L = lab[:, :, 0]

    sharp = float(
        cv2.Laplacian(
            gray, cv2.CV_64F
        ).var()
    )

    blur_need = float(np.clip(
        (250.0 - sharp) / 250.0,
        0.0, 1.0
    ))

    noise = _noise_sigma(
        cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    )

    brightness = float(L.mean())

    p1, p99 = np.percentile(L, (1, 99))

    contrast_range = float(p99 - p1)

    clip_hi = float(
        (L >= 250).mean() * 100
    )

    clip_lo = float(
        (L <= 6).mean() * 100
    )

    saturation = float(
        hsv[:, :, 1].mean()
    )

    cast_strength = float(math.hypot(
        lab[:, :, 1].mean() - 128,
        lab[:, :, 2].mean() - 128
    ))

    mono = (
        saturation < 14
        and cast_strength < 7
    )

    faces = _detect_faces(small)

    face_ratio = max(
        [fh / small.shape[0] for (_, _, _, fh) in faces],
        default=0.0
    )

    skin_ratio = float(
        (_skin_mask(small) > 0.5).mean()
    )

    portrait = bool(
        faces or skin_ratio > 0.10
    )

    # Photo condition flags
    blurry = sharp < 150
    very_blurry = sharp < 60
    noisy = noise > 4.0
    dark = brightness < 95
    bright = brightness > 170
    low_contrast = contrast_range < 150
    blown = clip_hi > 3.0
    dull = not mono and saturation < 60
    cast = (
        not mono
        and cast_strength > 18
        and not portrait
    )
    low_res = mp < 1.5

    # Quality score
    pts = 30 * np.clip(sharp / 300.0, 0, 1)

    pts += 15 * np.clip(
        1 - (noise - 1.5) / 6.0, 0, 1
    )

    pts += 20 * np.clip(
        1 - abs(brightness - 125) / 90.0,
        0, 1
    ) - min(6.0, clip_hi)

    pts += 15 * np.clip(
        contrast_range / 200.0, 0, 1
    )

    pts += (
        8 if mono
        else 10 * np.clip(saturation / 90.0, 0, 1)
    )

    pts += 10 * np.clip(mp / 2.0, 0, 1)

    score = int(
        np.clip(round(pts), 5, 99)
    )

    def level(bad, warn):
        return (
            "bad" if bad
            else "warn" if warn
            else "good"
        )

    chips = [
        (
            "Sharpness",
            "Blurry" if very_blurry
            else "Soft" if blurry
            else "Sharp",
            level(very_blurry, blurry)
        ),
        (
            "Noise",
            "Noisy" if noise > 6
            else "Some grain" if noisy
            else "Clean",
            level(noise > 6, noisy)
        ),
        (
            "Brightness",
            "Too dark" if brightness < 80
            else "Dim" if dark
            else "Too bright" if brightness > 185
            else "Bright" if bright
            else "Balanced",
            level(
                brightness < 80 or brightness > 185,
                dark or bright
            )
        ),
        (
            "Contrast",
            "Flat" if contrast_range < 110
            else "Low" if low_contrast
            else "Strong",
            level(
                contrast_range < 110,
                low_contrast
            )
        ),
        (
            "Colors",
            "Black & white" if mono
            else "Dull" if saturation < 35
            else "Muted" if dull
            else "Rich",
            "good" if mono
            else level(saturation < 35, dull)
        ),
        (
            "Resolution",
            f"{w}×{h}",
            level(mp < 0.5, low_res)
        )
    ]

    suggestions = []

    if blurry:
        suggestions.append((
            "🔍",
            "Needs sharpening",
            "The photo is soft. NEXORA will improve edge clarity."
        ))

    if noisy:
        suggestions.append((
            "🔇",
            "Needs noise reduction",
            "Grain or noise was found. It will be reduced before sharpening."
        ))

    if dark:
        suggestions.append((
            "🌙",
            "Needs brightening",
            "The photo is dark. Shadows will be lifted."
        ))

    if bright:
        suggestions.append((
            "☀️",
            "Too bright",
            "The photo is very bright. Tones will be balanced."
        ))

    if blown:
        suggestions.append((
            "💡",
            "Bright areas are clipped",
            "Some highlights are pure white and cannot be fully recovered."
        ))

    if low_contrast:
        suggestions.append((
            "🎚️",
            "Needs more contrast",
            "Local contrast will improve the appearance of the photo."
        ))

    if dull:
        suggestions.append((
            "🎨",
            "Needs richer colors",
            "Color vibrance will be increased carefully."
        ))

    if cast:
        suggestions.append((
            "🌈",
            "Color tint found",
            "A color cast will be corrected."
        ))

    if portrait:
        who = (
            f"{len(faces)} face{'s' if len(faces) > 1 else ''} detected"
            if faces else "Portrait detected"
        )

        suggestions.append((
            "🙂",
            who,
            "Face care is gentle and designed to preserve natural features."
        ))

    suggestions.append((
        "📐",
        "Upscale for zoom clarity",
        f"Current resolution: {w}×{h}px ({mp:.1f} MP)."
    ))

    if len(suggestions) == 1:
        suggestions.insert(0, (
            "✅",
            "Photo is in good shape",
            "Smart Auto will make careful improvements."
        ))

    severity = max(
        blur_need,
        float(np.clip((noise - 2) / 6, 0, 1)),
        0.6 if (dark or bright) else 0.0,
        0.5 if low_contrast else 0.0
    )

    recommended = {
        "mode": config.SMART_MODE,
        "strength": int(np.clip(
            45 + 45 * severity, 40, 90
        )),
        "size": (
            "4K Ultra HD"
            if max(w, h) < 2400
            else "Original size"
        ),
        "faces": portrait,
        "highlights": (
            25 if blown
            else 65 if dark
            else 50
        ),
        "vividness": (
            72 if dull
            else 35 if saturation > 120
            else 52
        ),
        "clarity": int(np.clip(
            55 + 30 * blur_need,
            55, 90
        ))
    }

    return {
        "width": w,
        "height": h,
        "mp": mp,
        "sharp": sharp,
        "blur_need": blur_need,
        "noise": noise,
        "brightness": brightness,
        "contrast_range": contrast_range,
        "clip_hi": clip_hi,
        "clip_lo": clip_lo,
        "saturation": saturation,
        "cast_strength": cast_strength,
        "mono": mono,
        "faces": len(faces),
        "face_ratio": face_ratio,
        "skin_ratio": skin_ratio,
        "portrait": portrait,
        "blurry": blurry,
        "noisy": noisy,
        "dark": dark,
        "bright": bright,
        "low_contrast": low_contrast,
        "blown": blown,
        "dull": dull,
        "cast": cast,
        "low_res": low_res,
        "score": score,
        "chips": chips,
        "suggestions": suggestions,
        "recommended": recommended
    }


# ============================================================
# UPSCALING
# ============================================================

def _upscale_classic(img, scale):
    """Classic OpenCV upscaling in steps of maximum 2x."""
    factor = float(scale)

    if factor <= 1.001:
        return img

    cur = img

    while factor > 1.001:
        step = min(factor, 2.0)

        nw = int(round(cur.shape[1] * step))
        nh = int(round(cur.shape[0] * step))

        cur = cv2.resize(
            cur,
            (nw, nh),
            interpolation=cv2.INTER_LANCZOS4
        )

        cur = _unsharp(cur, 0.20, 1.0)

        factor /= step

    return cur


def _resize_to_dimensions(img, width, height):
    """Resize an image to exact target dimensions."""
    if img.shape[1] == width and img.shape[0] == height:
        return img

    return cv2.resize(
        img,
        (width, height),
        interpolation=cv2.INTER_LANCZOS4
    )


# ============================================================
# FINAL DETAIL / COLOR PASS
# ============================================================

def _finish(
    bgr,
    scale,
    clarity,
    highlights,
    vividness,
    skin=None
):
    """
    Final detail pass.

    Skin areas receive less sharpening and color adjustment.
    """
    lab = cv2.cvtColor(
        bgr, cv2.COLOR_BGR2LAB
    )

    L = lab[:, :, 0].astype(np.float32)

    k = math.sqrt(max(float(scale), 1.0))

    c = float(
        np.clip(clarity, 0, 100)
    ) / 100.0

    if c > 0.01:

        b1 = cv2.GaussianBlur(
            L, (0, 0), 0.9 * k
        )

        b2 = cv2.GaussianBlur(
            L, (0, 0), 2.2 * k
        )

        b3 = cv2.GaussianBlur(
            L, (0, 0), 6.0 * k
        )

        detail = (
            (0.35 * c) * (L - b1)
            + (0.20 * c) * (b1 - b2)
            + (0.10 * c) * (b2 - b3)
        )

        if skin is not None:
            detail *= (1.0 - 0.90 * skin)

        enhanced = L + detail

        kernel = np.ones(
            (3, 3), np.uint8
        )

        lo = cv2.erode(L, kernel) - 10.0
        hi = cv2.dilate(L, kernel) + 10.0

        L = np.minimum(
            np.maximum(enhanced, lo),
            hi
        )

        del b1, b2, b3, detail, enhanced, lo, hi

    # Gentle highlight adjustment
    hl = float(
        np.clip(highlights, 0, 100)
    ) / 100.0

    if hl > 0.01:
        t = np.clip(
            L / 255.0, 0.0, 1.0
        )

        L = (
            L
            + 255.0 * hl * 0.16
            * 4.0 * t * t * (1.0 - t)
        )

    lab[:, :, 0] = np.clip(
        L, 0, 255
    ).astype(np.uint8)

    result = cv2.cvtColor(
        lab, cv2.COLOR_LAB2BGR
    )

    # Color adjustment
    v = float(
        np.clip(vividness, 0, 100)
    ) / 100.0

    colored = _saturation(
        _vibrance(result, 0.8 * v),
        1.0 + 0.16 * v
    )

    # Preserve natural skin color
    if skin is not None:
        mask = (0.85 * skin)[:, :, None]

        colored = np.clip(
            colored.astype(np.float32) * (1 - mask)
            + result.astype(np.float32) * mask,
            0, 255
        ).astype(np.uint8)

    return colored


# ============================================================
# ENHANCEMENT MODES
# ============================================================

def _mode_smart(img, strength, info):
    """Automatically improve only the detected weaknesses."""
    noise_need = float(np.clip(
        (info["noise"] - 2.0) / 6.0,
        0, 1
    ))

    img = _denoise(
        img,
        noise_need * (0.5 + 0.5 * strength)
    )

    if info["cast"]:
        img = _gray_world(
            img, 0.35 + 0.4 * strength
        )

    if info["low_contrast"]:
        img = _auto_contrast(img)

    img = _auto_brightness(img)

    img = _shadows_highlights(
        img,
        0.2 + 0.4 * strength,
        (
            0.15 + 0.3 * strength
            if info["blown"]
            else 0.08
        )
    )

    img = _clahe(
        img, 1.0 + 1.5 * strength
    )

    img = _vibrance(
        img, 0.2 + 0.35 * strength
    )

    img = _saturation(
        img, 1.03 + 0.1 * strength
    )

    return _smart_sharpen(
        img, info["blur_need"], strength
    )


def _mode_auto(img, strength):
    need = _blur_need_quick(img)

    img = _denoise(img, 0.3 * strength)
    img = _auto_contrast(img)
    img = _auto_brightness(img)

    img = _shadows_highlights(
        img,
        0.25 + 0.35 * strength,
        0.2 + 0.3 * strength
    )

    img = _clahe(
        img, 1.2 + 1.5 * strength
    )

    img = _vibrance(
        img, 0.3 + 0.4 * strength
    )

    img = _saturation(
        img, 1.06 + 0.12 * strength
    )

    return _smart_sharpen(
        img, need, strength
    )


def _mode_sharpen(img, strength):
    img = _denoise(img, 0.2 * strength)

    img = _unsharp(
        img, 0.5 + 1.3 * strength, 1.5
    )

    img = _unsharp(
        img, 0.25 + 0.5 * strength, 0.6
    )

    return _clahe(
        img, 0.8 + 0.8 * strength
    )


def _mode_denoise(img, strength):
    img = _denoise(
        img, 0.4 + 0.6 * strength
    )

    img = _auto_brightness(img)

    return _unsharp(
        img, 0.25 + 0.3 * strength, 1.0
    )


def _mode_old_photo(img, strength):
    img = _remove_specks(
        img, 0.4 + 0.5 * strength
    )

    img = _denoise(
        img, 0.6 * strength
    )

    img = _gray_world(
        img, 0.5 + 0.4 * strength
    )

    img = _auto_contrast(
        img, 0.5, 99.5
    )

    img = _auto_brightness(img)

    img = _clahe(
        img, 1.5 + 1.5 * strength
    )

    return _unsharp(
        img, 0.5 + 0.9 * strength, 1.3
    )


def _mode_portrait(img, strength):
    img = _denoise(
        img, 0.25 * strength
    )

    img = _auto_contrast(img)
    img = _auto_brightness(img)

    img = _clahe(
        img, 0.8 + 0.8 * strength
    )

    img = _saturation(
        img, 1.0 + 0.1 * strength
    )

    return _unsharp(
        img, 0.25 + 0.45 * strength, 1.2
    )


def _mode_colorful(img, strength):
    img = _denoise(
        img, 0.2 * strength
    )

    img = _auto_contrast(img)

    img = _clahe(
        img, 1.0 + 1.0 * strength
    )

    img = _saturation(
        img, 1.15 + 0.6 * strength
    )

    return _unsharp(
        img, 0.35 + 0.5 * strength, 1.2
    )


def _blur_need_quick(bgr):
    gray = cv2.cvtColor(
        bgr, cv2.COLOR_BGR2GRAY
    )

    h, w = gray.shape

    ratio = min(
        800.0 / max(h, w), 1.0
    )

    if ratio < 1.0:
        gray = cv2.resize(
            gray,
            None,
            fx=ratio,
            fy=ratio,
            interpolation=cv2.INTER_AREA
        )

    sharp = cv2.Laplacian(
        gray, cv2.CV_64F
    ).var()

    return float(np.clip(
        (250.0 - sharp) / 250.0,
        0.0, 1.0
    ))


_MODE_FUNCTIONS = {
    "Auto Enhance": _mode_auto,
    "Sharpen (Blurry photo)": _mode_sharpen,
    "Denoise (Noisy photo)": _mode_denoise,
    "Old Photo Restore": _mode_old_photo,
    "Portrait Boost": _mode_portrait,
    "Colorful Pop": _mode_colorful
}


# ============================================================
# MAIN ENHANCEMENT FUNCTION
# ============================================================

def enhance_image(
    img,
    mode=None,
    strength=60,
    scale=1.0,
    face_fix=True,
    highlights=50,
    vividness=50,
    clarity=60,
    info=None,
    upscaler=None
):
    """
    Main function used by app.py.

    img:
        PIL image.

    mode:
        Enhancement mode from config.MODES.

    strength:
        0 to 100.

    scale:
        Requested output scale.

    face_fix:
        Apply gentle face care while preserving original features.

    highlights:
        0 to 100.

    vividness:
        0 to 100.

    clarity:
        0 to 100.

    info:
        Optional output from analyze_image(img).

    upscaler:
        Optional AI function: upscaler(bgr, scale).

    Returns:
        (enhanced PIL image, report dictionary)
    """

    mode = mode or config.SMART_MODE

    strength = float(
        np.clip(strength, 0, 100)
    )

    s = strength / 100.0

    original_width, original_height = img.size

    bgr = _pil_to_cv(img)

    smart = (
        mode == config.SMART_MODE
    )

    if smart and info is None:
        info = analyze_image(img)

    if smart:
        bgr = _mode_smart(
            bgr, s, info
        )

        clarity = clarity * (
            0.55 + 0.45 * info["blur_need"] + 0.15
        )

    else:
        function = _MODE_FUNCTIONS.get(
            mode, _mode_auto
        )

        bgr = function(bgr, s)

    # --------------------------------------------------------
    # Natural face care
    # --------------------------------------------------------

    faces_found = 0

    if face_fix or mode == "Portrait Boost":

        faces = _detect_faces(bgr)

        # Very light smoothing: no artificial glow or face redesign.
        smooth = 0.04 + 0.04 * s

        bgr, faces_found = _enhance_faces(
            bgr,
            faces,
            smooth=smooth,
            sharp=0.0
        )

    # --------------------------------------------------------
    # Calculate safe output dimensions (maximum 4K)
    # --------------------------------------------------------

    requested_scale = max(
        1.0, float(scale)
    )

    max_side = 4096

    safe_scale = min(
        requested_scale,
        max_side / max(original_width, original_height)
    )

    target_width = max(
        1,
        int(round(original_width * safe_scale))
    )

    target_height = max(
        1,
        int(round(original_height * safe_scale))
    )

    # --------------------------------------------------------
    # Upscaling: AI first, classic fallback
    # --------------------------------------------------------

    ai_used = False
    ai_error = None

    if safe_scale > 1.001:

        if upscaler is not None:

            try:
                ai_result = upscaler(
                    bgr.copy(),
                    float(safe_scale)
                )

                # Validate the AI output.
                if (
                    not isinstance(ai_result, np.ndarray)
                    or ai_result.ndim != 3
                    or ai_result.shape[2] != 3
                    or ai_result.size == 0
                ):
                    raise ValueError(
                        "AI upscaler returned an invalid image."
                    )

                if not np.isfinite(ai_result).all():
                    raise ValueError(
                        "AI upscaler returned invalid pixel values."
                    )

                bgr = np.clip(
                    ai_result, 0, 255
                ).astype(np.uint8)

                ai_used = True

            except Exception as error:
                ai_error = str(error)

                bgr = _upscale_classic(
                    bgr, safe_scale
                )

        else:
            bgr = _upscale_classic(
                bgr, safe_scale
            )

        # Ensure exact output dimensions.
        # This also prevents an AI model from exceeding 4K.
        bgr = _resize_to_dimensions(
            bgr,
            target_width,
            target_height
        )

    # --------------------------------------------------------
    # Final detail and color pass
    # --------------------------------------------------------

    skin = None

    if face_fix or mode == "Portrait Boost":
        skin = _skin_mask(bgr)

    bgr = _finish(
        bgr,
        safe_scale,
        clarity,
        highlights,
        vividness,
        skin
    )

    # --------------------------------------------------------
    # Final output
    # --------------------------------------------------------

    out = _cv_to_pil(bgr)

    report = {
        "mode": mode,
        "ai_used": ai_used,
        "ai_error": ai_error,
        "faces": faces_found,
        "size": out.size,
        "scale": safe_scale
    }

    return out, report
