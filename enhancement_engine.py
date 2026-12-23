"""
NEXORA Smart Image Lab - enhancement_engine.py
Fast, natural photo analysis + adaptive Remini-inspired enhancement pipeline.
Ensures Fast Enhancement stays pure OpenCV-only (no heavy AI or slow NLM/face cascades),
while Ultra HD / Professional AI / Smart Auto apply natural post-AI polish without harsh contrast.
"""
import math

import cv2
import numpy as np
from PIL import Image

import config


def _pil_to_cv(img: Image.Image) -> np.ndarray:
    """Convert PIL RGB to a contiguous OpenCV BGR array with one output allocation."""
    rgb = np.asarray(img.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _cv_to_pil(bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(bgr, 0, 255).astype(np.uint8)[:, :, ::-1])


def _blend(a, b, alpha):
    alpha = float(np.clip(alpha, 0.0, 1.0))
    return cv2.addWeighted(a, 1.0 - alpha, b, alpha, 0)


def _denoise(img, s):
    """Adaptive denoising: cap expensive NLM work on large CPU-only images."""
    s = float(np.clip(s, 0.0, 1.0))
    if s <= 0.02:
        return img

    h = 3.0 + 7.5 * s
    height, width = img.shape[:2]
    pixels = height * width

    # NLM scales poorly with image area. Process a reduced copy on large
    # images, then blend the result back to retain original high-frequency detail.
    if pixels > 1_200_000:
        max_side = 1280
        ratio = max_side / float(max(height, width))
        small = cv2.resize(
            img,
            (max(1, int(round(width * ratio))), max(1, int(round(height * ratio)))),
            interpolation=cv2.INTER_AREA,
        )
        denoised = cv2.fastNlMeansDenoisingColored(
            small, None, h, h, 5, 9
        )
        denoised = cv2.resize(
            denoised, (width, height), interpolation=cv2.INTER_LINEAR
        )
        # A restrained blend avoids waxy textures and limits the change in
        # detail caused by downsampling before denoising.
        amount = float(np.clip(0.30 + 0.45 * s, 0.30, 0.75))
        return cv2.addWeighted(img, 1.0 - amount, denoised, amount, 0)

    template, search = (5, 11) if pixels > 750_000 else (7, 13)
    return cv2.fastNlMeansDenoisingColored(img, None, h, h, template, search)


def _unsharp(img, amount, radius=1.2):
    if amount <= 0:
        return img
    blur = cv2.GaussianBlur(img, (0, 0), radius)
    return cv2.addWeighted(img, 1.0 + amount, blur, -amount, 0)


def _smart_sharpen(img, blur_need, strength):
    """Apply adaptive, noise-aware sharpening to luminance only.

    Shared by the three Pro Studio restoration modes and AI fallback paths.
    Keeps colour stable and reduces sharpening on portraits and noisy images.
    """
    if not isinstance(img, np.ndarray) or img.ndim != 3 or img.shape[2] != 3:
        return img
    if img.size == 0:
        return img

    need = float(np.clip(blur_need, 0.0, 1.0))
    s = float(np.clip(strength, 0.0, 1.0))
    amount = 0.10 + (0.24 * need) + (0.12 * s)
    # Avoid exaggerated edges on faces and noisy/compressed photos.
    amount = float(np.clip(amount, 0.08, 0.46))
    # The caller's analysis metadata is not available here; keep the base
    # sharpening deliberately restrained and luminance-only.
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    luminance = lab[:, :, 0].astype(np.float32)
    softened = cv2.GaussianBlur(luminance, (0, 0), 0.85)
    detail = luminance - softened
    sharpened = np.clip(luminance + detail * amount, 0.0, 255.0)
    lab[:, :, 0] = sharpened.astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def _restore_source_texture(source, enhanced, strength=0.30, noise_sigma=0.0):
    """Carry genuine fine texture from the full image into the AI result.

    This is applied uniformly to the whole frame (not just detected faces).
    The source high-frequency residual is resized to the AI output dimensions
    and blended gently, helping retain background detail that super-resolution
    models can smooth. Lower strength is used for noisy inputs by the caller.
    """
    amount = float(np.clip(strength, 0.0, 0.40))
    if amount <= 0.0:
        return enhanced
    if (
        not isinstance(source, np.ndarray)
        or not isinstance(enhanced, np.ndarray)
        or source.ndim != 3
        or enhanced.ndim != 3
        or source.shape[2] != 3
        or enhanced.shape[2] != 3
        or source.size == 0
        or enhanced.size == 0
    ):
        return enhanced

    src = source.astype(np.float32)
    base = cv2.GaussianBlur(src, (0, 0), 1.0)
    residual = src - base
    # Soft-threshold weak high-frequency fluctuations before restoring texture.
    # This keeps stronger real edges while reducing fine sensor/compression grain.
    noise_floor = float(np.clip(noise_sigma, 0.0, 30.0)) * 0.45
    if noise_floor > 0.0:
        residual = np.sign(residual) * np.maximum(
            np.abs(residual) - noise_floor, 0.0
        )
    out_h, out_w = enhanced.shape[:2]
    if residual.shape[:2] != (out_h, out_w):
        residual = cv2.resize(
            residual, (out_w, out_h), interpolation=cv2.INTER_CUBIC
        )
    restored = enhanced.astype(np.float32) + amount * residual
    return np.clip(restored, 0, 255).astype(np.uint8)


def _clahe(img, clip=1.2, grid=8):
    if clip <= 0:
        return img
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def _auto_contrast(img, low=0.5, high=99.5, strength=0.45):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    lo, hi = np.percentile(l, (low, high))
    if hi - lo < 12:
        return img
    l_stretch = np.clip((l.astype(np.float32) - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)
    out = cv2.cvtColor(cv2.merge((l_stretch, a, b)), cv2.COLOR_LAB2BGR)
    return _blend(img, out, strength)


def _auto_brightness(img, target=128):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mean = float(np.clip(gray.mean(), 20, 235))
    gamma = np.log(target / 255.0) / np.log(mean / 255.0)
    gamma = float(np.clip(gamma, 0.68, 1.32))
    if abs(gamma - 1.0) < 0.05:
        return img
    lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(img, lut)


def _saturation(img, factor):
    if abs(factor - 1.0) < 0.02:
        return img
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * factor, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def _vibrance(img, amount):
    if amount <= 0:
        return img
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    sat = hsv[:, :, 1] / 255.0
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * (1.0 + amount * (1.0 - sat)), 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def _gray_world(img, amount=1.0):
    f = img.astype(np.float32)
    means = f.reshape(-1, 3).mean(axis=0)
    gray = means.mean()
    gains = gray / np.maximum(means, 1.0)
    corrected = np.clip(f * gains, 0, 255).astype(np.uint8)
    return _blend(img, corrected, amount)


def _remove_specks(img, amount=0.6):
    return _blend(img, cv2.medianBlur(img, 3), amount)


def _shadows_highlights(img, shadow=0.35, highlight=0.20):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l = lab[:, :, 0].astype(np.float32) / 255.0
    l = l + shadow * 0.36 * (1.0 - l) ** 2
    l = l - highlight * 0.22 * l ** 3
    lab[:, :, 0] = (np.clip(l, 0, 1) * 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def _adaptive_smart_detail(img, info, strength):
    """Recover visible luminance detail while suppressing noise and halo growth.

    Unlike global unsharp masking, this uses a soft noise threshold and a
    bounded single-scale detail layer. Portraits and noisy images receive a
    lighter treatment so skin and grain are not exaggerated.
    """
    info = info or {}
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    luminance = lab[:, :, 0].astype(np.float32)
    base = cv2.GaussianBlur(luminance, (0, 0), 1.05)
    residual = luminance - base

    noise = float(np.clip(info.get("noise", 0.0) or 0.0, 0.0, 24.0))
    threshold = max(1.0, noise * 0.42)
    detail = np.sign(residual) * np.maximum(np.abs(residual) - threshold, 0.0)

    need = float(np.clip(info.get("blur_need", 0.35), 0.0, 1.0))
    amount = 0.34 + 0.34 * need + 0.10 * float(np.clip(strength, 0.0, 1.0))
    if info.get("portrait"):
        amount *= 0.72
    if info.get("noisy"):
        amount *= 0.68

    # Bound the correction to avoid bright/dark ringing around strong edges.
    luminance = np.clip(luminance + np.clip(detail, -10.0, 10.0) * amount, 0.0, 255.0)
    lab[:, :, 0] = luminance.astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


_face_cascade = None


def _get_face_cascade():
    global _face_cascade
    if _face_cascade is None:
        try:
            path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            cascade = cv2.CascadeClassifier(path)
            _face_cascade = cascade if not cascade.empty() else False
        except Exception:
            _face_cascade = False
    return _face_cascade


def _detect_faces(img):
    cascade = _get_face_cascade()
    if not cascade:
        return []
    h, w = img.shape[:2]
    ratio = 640.0 / max(h, w)
    small = cv2.resize(img, None, fx=ratio, fy=ratio) if ratio < 1 else img
    ratio = min(ratio, 1.0)
    gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=1.08,
        minNeighbors=4,
        minSize=(max(32, int(w * ratio * 0.045)),) * 2,
    )
    return [
        (int(x / ratio), int(y / ratio), int(fw / ratio), int(fh / ratio))
        for (x, y, fw, fh) in faces
    ]


def _enhance_faces(img, faces, smooth=0.05, sharp=0.35):
    if not faces:
        return img, 0

    out = img.copy()
    H, W = img.shape[:2]

    for (x, y, w, h) in faces:
        pad = int(0.14 * max(w, h))
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
        roi = out[y0:y1, x0:x1]
        if roi.size == 0:
            continue

        d = min(11, max(5, int(0.025 * max(w, h)) | 1))
        smoothed = cv2.bilateralFilter(roi, d, 30, 30)
        enhanced = _blend(roi, smoothed, smooth)
        enhanced = _unsharp(enhanced, sharp, radius=0.95)

        mask = np.zeros(roi.shape[:2], dtype=np.float32)
        cv2.ellipse(
            mask,
            ((x1 - x0) // 2, (y1 - y0) // 2),
            (max(1, int((x1 - x0) * 0.46)), max(1, int((y1 - y0) * 0.48))),
            0, 0, 360, 1.0, -1,
        )
        k = max(3, (int(0.15 * max(w, h)) | 1))
        mask = cv2.GaussianBlur(mask, (k, k), 0)[:, :, None]

        # OpenCV performs the weighted blend without allocating two explicit
        # full-size float32 ROI copies.
        blended = cv2.blendLinear(
            roi, enhanced, 1.0 - mask[:, :, 0], mask[:, :, 0]
        )
        out[y0:y1, x0:x1] = blended
        del smoothed, enhanced, mask, blended

    return out, len(faces)


def _smart_auto_tone_finish(img, strength=1.0, info=None):
    """Balance Smart Auto exposure, protect highlights and add natural contrast."""
    info = info or {}
    s = float(np.clip(strength, 0.0, 1.0))
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    luminance = lab[:, :, 0].astype(np.float32)
    median_luma = float(np.median(luminance))
    if median_luma < 112.0:
        exposure = 3.0 + 2.0 * s
    elif median_luma < 126.0:
        exposure = 1.5 + 1.5 * s
    elif median_luma > 184.0:
        exposure = -2.5
    else:
        exposure = 0.5
    contrast = 1.13 + 0.035 * s
    if info.get("portrait"):
        contrast = 1.08 + 0.02 * s
    luminance = 128.0 + (luminance - 128.0) * contrast + exposure
    highlight = np.clip((luminance - 205.0) / 50.0, 0.0, 1.0)
    luminance -= 10.0 * highlight * highlight
    lab[:, :, 0] = np.clip(luminance, 0.0, 255.0).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

def _smart_auto_face_brightness(img, strength=1.0):
    """Gently lift face luminance only in Smart Auto; leave the background unchanged."""
    faces = _detect_faces(img)
    if not faces:
        return img

    out = img.copy()
    height, width = img.shape[:2]
    amount = float(np.clip(strength, 0.0, 1.0))
    for (x, y, fw, fh) in faces:
        # Slightly expand the detected face box, then feather an oval mask so
        # the brightness transition blends naturally into nearby pixels.
        pad_x = int(fw * 0.10)
        pad_y = int(fh * 0.12)
        x0, y0 = max(0, x - pad_x), max(0, y - pad_y)
        x1, y1 = min(width, x + fw + pad_x), min(height, y + fh + pad_y)
        roi = out[y0:y1, x0:x1]
        if roi.size == 0:
            continue

        rh, rw = roi.shape[:2]
        mask = np.zeros((rh, rw), dtype=np.float32)
        cv2.ellipse(
            mask,
            (rw // 2, rh // 2),
            (max(1, int(rw * 0.47)), max(1, int(rh * 0.48))),
            0, 0, 360, 1.0, -1,
        )
        blur_size = max(3, (int(min(rw, rh) * 0.12) | 1))
        mask = cv2.GaussianBlur(mask, (blur_size, blur_size), 0)

        lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
        luminance = lab[:, :, 0].astype(np.float32)
        # Prioritize darker facial areas and protect already-bright highlights.
        lift = (6.5 * amount) * np.power(1.0 - luminance / 255.0, 1.25)
        lab[:, :, 0] = np.clip(
            luminance + lift * mask, 0.0, 255.0
        ).astype(np.uint8)
        out[y0:y1, x0:x1] = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    return out


def _skin_mask(bgr):
    h, w = bgr.shape[:2]
    r = 520.0 / max(h, w)
    small = cv2.resize(bgr, None, fx=r, fy=r, interpolation=cv2.INTER_AREA) if r < 1 else bgr
    Y, Cr, Cb = cv2.split(cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb))
    m = ((Cr >= 134) & (Cr <= 176) & (Cb >= 80) & (Cb <= 126) & (Y >= 72)).astype(np.uint8) * 255
    k = max(3, int(0.006 * max(small.shape[:2])) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k * 3 | 1, k * 3 | 1), np.uint8))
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
        max_face_side = max(max(fw, fh) for (_, _, fw, fh) in faces)
        k = max(3, int(0.12 * max_face_side) | 1)
        region = cv2.GaussianBlur(region, (k, k), 0)
        mask = mask * region
        strength = 1.0
    else:
        strength = 0.8

    if float(mask.max()) < 0.05:
        return img

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0].astype(np.float32)
    t = np.clip(L / 255.0, 0.0, 1.0)
    knee = np.clip((0.97 - t) / 0.20, 0.0, 1.0)
    lift = 20.0 * amount * strength * np.sqrt(np.clip(4.0 * t * (1.0 - t), 0.0, 1.0)) * knee
    L = L + mask * lift
    lab[:, :, 0] = np.clip(L, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def _face_light_after(img, amount, skin=None):
    amount = float(np.clip(amount, 0.0, 1.0))
    if amount <= 0.01:
        return img

    H, W = img.shape[:2]
    if skin is None:
        skin = _skin_mask(img)

    faces = _detect_faces(img)
    if faces:
        region = np.zeros((H, W), np.float32)
        for (x, y, w, h) in faces:
            cx, cy = x + w / 2.0, y + h * 0.60
            cv2.ellipse(
                region,
                (int(cx), int(cy)),
                (max(1, int(w * 0.72)), max(1, int(h * 0.95))),
                0,
                0,
                360,
                1.0,
                -1,
            )
        max_face_side = max(max(fw, fh) for (_, _, fw, fh) in faces)
        k = max(5, int(0.14 * max_face_side) | 1)
        region = cv2.GaussianBlur(region, (k, k), 0)
        mask = np.clip(0.75 * (skin * region) + 0.25 * skin, 0.0, 1.0)
    else:
        mask = skin * 0.85

    if float(mask.max()) < 0.05:
        return img

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0]
    t = np.clip(L / 255.0, 0.0, 1.0)

    eye_protect = np.clip((t - 0.10) / 0.18, 0.0, 1.0)
    hi_protect = np.clip((0.96 - t) / 0.22, 0.0, 1.0)

    lift = 36.0 * amount * eye_protect * hi_protect * (1.0 - 0.35 * t)
    shadow_fill = 18.0 * amount * eye_protect * hi_protect * ((1.0 - t) ** 1.6)
    lab[:, :, 0] = np.clip(L + mask * (lift + shadow_fill), 0.0, 255.0)

    lab[:, :, 1] = 128.0 + (lab[:, :, 1] - 128.0) * (1.0 - 0.14 * amount * mask)
    lab[:, :, 2] = 128.0 + (lab[:, :, 2] - 128.0) * (1.0 - 0.10 * amount * mask)

    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def _noise_sigma(gray):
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


def _compression_artifacts(gray):
    h, w = gray.shape
    if h < 32 or w < 32:
        return 1.0
    g = gray.astype(np.float32)
    dh = np.abs(g[:, 1:] - g[:, :-1])
    dv = np.abs(g[1:, :] - g[:-1, :])

    h_idx = np.arange(dh.shape[1])
    v_idx = np.arange(dv.shape[0])
    bh_mask = (h_idx % 8) == 7
    bv_mask = (v_idx % 8) == 7

    bh = float(dh[:, bh_mask].mean()) if bh_mask.any() else 0.0
    ih = float(dh[:, ~bh_mask].mean()) if (~bh_mask).any() else 1.0
    bv = float(dv[bv_mask, :].mean()) if bv_mask.any() else 0.0
    iv = float(dv[~bv_mask, :].mean()) if (~bv_mask).any() else 1.0

    return float(max(0.0, 0.5 * ((bh / max(ih, 0.5)) + (bv / max(iv, 0.5)))))


def smart_ai_needed(info: dict) -> bool:
    """Choose lightweight AI restoration when measured defects justify its CPU cost.

    Smart Enhancement uses the fast default model on a bounded working image.
    Clean photos stay on the quick OpenCV path; moderate blur, genuinely small
    images, and visible compression can use AI without forcing AI on every upload.
    """
    if not info:
        return False

    sharpness = float(info.get("sharp", 999.0) or 999.0)
    megapixels = float(info.get("mp", 999.0) or 999.0)
    compression = float(info.get("compression", 0.0) or 0.0)

    moderate_blur = bool(info.get("blurry")) and sharpness < 145.0
    very_blurry = sharpness < 60.0
    low_resolution = bool(info.get("low_res")) and megapixels <= 1.0
    visible_compression = bool(info.get("compressed")) and compression >= 1.35

    return bool(
        very_blurry
        or moderate_blur
        or low_resolution
        or visible_compression
    )


def _build_quality_profile(info: dict) -> dict:
    """Convert measured image signals into a conservative, actionable processing plan."""
    data = info or {}
    blurry = bool(data.get("blurry"))
    very_blurry = bool(data.get("very_blurry"))
    noisy = bool(data.get("noisy"))
    compressed = bool(data.get("compressed"))
    heavy_compressed = bool(data.get("heavy_compressed"))
    low_res = bool(data.get("low_res"))
    lighting = bool(data.get("dark") or data.get("bright"))
    tonal = bool(data.get("low_contrast"))
    color = bool(data.get("dull") or data.get("cast"))
    portrait = bool(data.get("portrait"))
    archival_candidate = bool(data.get("archival_candidate"))
    orientation = data.get("orientation", "square")

    issues = []
    operations = []
    if blurry:
        issues.append("blur")
        operations.append("Restore fine detail")
    if noisy:
        issues.append("noise")
        operations.append("Reduce image noise")
    if compressed:
        issues.append("compression")
        operations.append("Reduce compression artifacts")
    if lighting:
        issues.append("lighting")
        operations.append("Balance exposure and shadows")
    if tonal:
        issues.append("low contrast")
        operations.append("Improve tonal contrast")
    if color:
        issues.append("colour")
        operations.append("Correct colour balance")
    if low_res:
        issues.append("low resolution")
        operations.append("Upscale for larger viewing")
    if portrait:
        operations.append("Use conservative face-detail protection")
    if archival_candidate:
        operations.append("Apply gentle monochrome/archival-style tonal cleanup")

    needs_ai = bool(blurry or compressed or low_res)
    needs_denoise = noisy
    needs_tone = bool(lighting or tonal)
    needs_color = color
    major_issues = sum((blurry, noisy, compressed, low_res, lighting, tonal, color))

    if very_blurry or heavy_compressed or major_issues >= 3:
        processing_level = "Intensive"
    elif major_issues:
        processing_level = "Balanced"
    else:
        processing_level = "Light"

    if not operations:
        operations.append("No major correction needed; use light enhancement only")

    return {
        "issues": issues,
        "operations": operations,
        "processing_level": processing_level,
        "content_type": (
            "portrait" if portrait else
            "archival_candidate" if archival_candidate else
            "landscape" if orientation == "landscape" else "general"
        ),
        "needs_ai": needs_ai,
        "needs_denoise": needs_denoise,
        "needs_tone": needs_tone,
        "needs_color": needs_color,
        "needs_upscale": low_res,
        "avoid_overprocessing": major_issues == 0,
        "summary": (
            "AI restoration is justified by the measured image issues."
            if needs_ai else
            "A lighter workflow is sufficient; avoid unnecessary AI processing."
            if major_issues <= 1 else
            "Use targeted corrections and avoid applying unrelated effects."
        ),
    }



def compare_image_quality(before, after):
    """Compare sharpness, noise and edge detail on a shared pixel grid.

    The enhanced image is resized to the original dimensions for measurement,
    so a larger export does not receive an artificial score advantage merely
    because it contains more pixels. This is a diagnostic, not a perceptual
    quality guarantee.
    """
    before_bgr = _pil_to_cv(before) if isinstance(before, Image.Image) else np.asarray(before)
    after_bgr = _pil_to_cv(after) if isinstance(after, Image.Image) else np.asarray(after)
    if (
        before_bgr.ndim != 3 or before_bgr.shape[2] != 3 or before_bgr.size == 0
        or after_bgr.ndim != 3 or after_bgr.shape[2] != 3 or after_bgr.size == 0
    ):
        raise ValueError("Quality comparison expects two non-empty three-channel images.")
    if before_bgr.dtype != np.uint8 or after_bgr.dtype != np.uint8:
        raise ValueError("Quality comparison expects uint8 image data.")

    height, width = before_bgr.shape[:2]
    resized = after_bgr.shape[:2] != (height, width)
    if resized:
        interpolation = (
            cv2.INTER_AREA
            if after_bgr.shape[0] >= height and after_bgr.shape[1] >= width
            else cv2.INTER_LANCZOS4
        )
        after_bgr = cv2.resize(after_bgr, (width, height), interpolation=interpolation)
    def measure(image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_32F).var())
        noise = float(_noise_sigma(gray))
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        edge_detail = float(np.mean(cv2.magnitude(gx, gy)))
        return {
            "sharpness": round(sharpness, 3),
            "noise": round(noise, 3),
            "edge_detail": round(edge_detail, 3),
        }

    before_metrics = measure(before_bgr)
    after_metrics = measure(after_bgr)
    delta = {
        key: round(after_metrics[key] - before_metrics[key], 3)
        for key in before_metrics
    }

    # Translate raw metric changes into cautious, human-readable signals.
    # Sharpness/edge increases can also come from oversharpening, so this is
    # diagnostic guidance rather than a perceptual quality score.
    signals = []
    positive = 0
    negative = 0
    for key, label in (
        ("sharpness", "Sharpness"),
        ("edge_detail", "Edge detail"),
        ("noise", "Noise estimate"),
    ):
        baseline = abs(float(before_metrics[key]))
        threshold = max(0.5 if key != "sharpness" else 1.0, baseline * 0.05)
        change = delta[key]
        improved = change < -threshold if key == "noise" else change > threshold
        declined = change > threshold if key == "noise" else change < -threshold
        if improved:
            positive += 1
            signals.append(f"{label}: improved")
        elif declined:
            negative += 1
            signals.append(f"{label}: increased risk / declined")
        else:
            signals.append(f"{label}: no substantial change")

    if positive and not negative:
        assessment = "Measured indicators improved overall."
    elif negative and not positive:
        assessment = "One or more measured indicators declined; inspect the image before keeping this result."
    elif positive and negative:
        assessment = "Mixed result: some indicators improved while others declined."
    else:
        assessment = "No substantial change was detected in these indicators."

    return {
        "comparison_size": (width, height),
        "enhanced_resized_for_comparison": bool(resized),
        "before": before_metrics,
        "after": after_metrics,
        "delta": delta,
        "signals": signals,
        "assessment": assessment,
        "note": (
            "Measurements use the original image dimensions. They are useful diagnostics, "
            "not a guarantee of perceived quality or facial-identity preservation. "
            "Higher sharpness or edge detail can also reflect oversharpening."
        ),
    }


def analyze_image(img):
    bgr = _pil_to_cv(img)
    h, w = bgr.shape[:2]
    mp = w * h / 1e6

    r = 720.0 / max(h, w)
    small = cv2.resize(bgr, None, fx=r, fy=r, interpolation=cv2.INTER_AREA) if r < 1 else bgr
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    L = lab[:, :, 0]

    sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    blur_need = float(np.clip((250.0 - sharp) / 250.0, 0.0, 1.0))

    # Use the full analysis-sized image rather than a center-only crop, so
    # noise and blocking estimates represent more of the photo without
    # allocating another full-resolution grayscale image.
    noise = _noise_sigma(gray)
    compression = _compression_artifacts(gray)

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
    orientation = (
        "landscape" if w > h * 1.08 else
        "portrait" if h > w * 1.08 else
        "square"
    )

    blurry = sharp < 150
    very_blurry = sharp < 60
    noisy = noise > 4.0
    compressed = compression > 1.25
    heavy_compressed = compression > 1.48
    dark = brightness < 95
    bright = brightness > 170
    low_contrast = contrast_range < 150
    blown = clip_hi > 3.0
    dull = (not mono) and saturation < 60
    cast = (not mono) and cast_strength > 18 and not portrait
    low_res = mp < 1.5
    # This is a conservative visual-condition hint, not proof of a photo's age.
    archival_candidate = bool(mono and low_contrast and (noisy or compressed))

    pts = 28 * np.clip(sharp / 300.0, 0, 1)
    pts += 14 * np.clip(1 - (noise - 1.5) / 6.0, 0, 1)
    pts += 10 * np.clip(1 - (compression - 1.05) / 0.55, 0, 1)
    pts += 18 * np.clip(1 - abs(brightness - 125) / 90.0, 0, 1) - min(6.0, clip_hi)
    pts += 12 * np.clip(contrast_range / 200.0, 0, 1)
    pts += (8 if mono else 8 * np.clip(saturation / 90.0, 0, 1))
    pts += 10 * np.clip(mp / 2.0, 0, 1)
    score = int(np.clip(round(pts), 5, 99))

    def level(bad, warn):
        return "bad" if bad else ("warn" if warn else "good")

    chips = [
        ("Sharpness", "Blurry" if very_blurry else "Soft" if blurry else "Sharp",
         level(very_blurry, blurry)),
        ("Noise", "Noisy" if noise > 6 else "Some grain" if noisy else "Clean",
         level(noise > 6, noisy)),
        ("Compression", "Heavy blocks" if heavy_compressed else "Mild blocks" if compressed else "Clean",
         level(heavy_compressed, compressed)),
        ("Brightness", "Too dark" if brightness < 80 else "Dim" if dark else
         "Too bright" if brightness > 185 else "Bright" if bright else "Balanced",
         level(brightness < 80 or brightness > 185, dark or bright)),
        ("Contrast", "Flat" if contrast_range < 110 else "Low" if low_contrast else "Strong",
         level(contrast_range < 110, low_contrast)),
        ("Colors", "Black & white" if mono else "Dull" if saturation < 35 else
         "Muted" if dull else "Rich", "good" if mono else level(saturation < 35, dull)),
        ("Resolution", f"{w}×{h}", level(mp < 0.5, low_res)),
    ]

    sug = []
    if blurry:
        sug.append(("🔍", "Low sharpness → Real-ESRGAN AI / Deblur recommended",
                    f"Laplacian variance is {sharp:.0f}. Smart Auto / Ultra HD will restore crisp edges."))
    if noisy:
        sug.append(("🔇", "High noise → Noise reduction",
                    f"Noise sigma measured at {noise:.1f}. Grain is cleaned gently prior to detail recovery."))
    if compressed:
        sug.append(("🧱", "Compression artifacts → Real-ESRGAN AI",
                    f"8×8 blockiness index is {compression:.2f}. AI restoration smooths blocking and recovers texture."))
    if dark:
        sug.append(("🌙", "Low brightness → Shadow & lighting recovery",
                    f"Mean luminance is {brightness:.0f}/255. Shadow lift reveals detail without harsh contrast."))
    if bright:
        sug.append(("☀️", "High brightness → Exposure & highlight control",
                    f"Mean luminance is {brightness:.0f}/255. Tones will be balanced cleanly."))
    if blown:
        sug.append(("💡", "Clipped highlights detected",
                    f"{clip_hi:.1f}% of pixels are near pure white. Highlight protection is active."))
    if low_contrast:
        sug.append(("🎚️", "Low contrast → Balanced tonal contrast",
                    f"Dynamic range is {contrast_range:.0f}/255. Gentle adaptive contrast adds natural depth."))
    if dull:
        sug.append(("🎨", "Muted colors → Color restoration",
                    "Saturation is low. Vibrance boost restores natural color richness."))
    if cast:
        sug.append(("🌈", "Color tint detected",
                    "Color cast detected and will be neutralized gently."))
    if portrait:
        who = (f"{len(faces)} face{'s' if len(faces) > 1 else ''} detected" if faces
               else "Portrait region detected")
        sug.append(("🙂", f"{who} → Identity-preserving face care",
                    "Face reconstruction stays OFF by default; AI upscaling can still synthesize fine facial details."))
    if low_res:
        sug.append(("📐", "Low resolution → 2x/4x AI Upscaling",
                    f"Image is {w}×{h}px ({mp:.2f} MP). 2x Upscaling or 4K improves zoom clarity."))
    else:
        sug.append(("📐", "Resolution check",
                    f"Image is {w}×{h}px ({mp:.1f} MP). Ready for fast HD or 4K processing."))

    if len(sug) == 1:
        sug.insert(0, ("✅", "Photo is well-balanced",
                       "Fast Enhancement or HD Enhancement will refine texture quickly."))

    severity = max(
        blur_need,
        float(np.clip((noise - 2) / 6, 0, 1)),
        0.6 if (dark or bright) else 0.0,
        0.5 if low_contrast else 0.0,
    )

    if very_blurry or heavy_compressed:
        rec_mode = "Professional AI Restoration"
    elif blurry or low_res:
        rec_mode = "Ultra HD Enhancement"
    elif portrait:
        rec_mode = "Portrait Enhancement"
    else:
        rec_mode = config.SMART_MODE

    recommended = {
        "mode": rec_mode,
        "strength": int(np.clip(45 + 38 * severity, 40, 82)),
        "size": "2x Upscaling" if max(w, h) < 1400 else "Original Resolution",
        "faces": portrait,
        "face_glow": 48 if portrait else 0,
        "face_light": 40 if portrait else 25,
        "highlights": 25 if blown else (58 if dark else 45),
        "vividness": 60 if dull else (32 if saturation > 120 else 45),
        "clarity": int(np.clip(45 + 25 * blur_need, 45, 72)),
        "use_ai": bool(very_blurry or blurry or compressed or low_res),
    }

    quality_profile = _build_quality_profile({
        "blurry": blurry,
        "very_blurry": very_blurry,
        "noisy": noisy,
        "compressed": compressed,
        "heavy_compressed": heavy_compressed,
        "low_res": low_res,
        "dark": dark,
        "bright": bright,
        "low_contrast": low_contrast,
        "dull": dull,
        "cast": cast,
        "portrait": portrait,
        "orientation": orientation,
        "archival_candidate": archival_candidate,
    })

    return {
        "width": w, "height": h, "mp": mp,
        "sharp": sharp, "blur_need": blur_need, "noise": noise,
        "compression": compression, "compressed": compressed,
        "brightness": brightness, "contrast_range": contrast_range,
        "clip_hi": clip_hi, "clip_lo": clip_lo,
        "saturation": saturation, "cast_strength": cast_strength, "mono": mono,
        "faces": len(faces), "face_ratio": face_ratio,
        "skin_ratio": skin_ratio, "portrait": portrait, "orientation": orientation,
        "archival_candidate": archival_candidate,
        "blurry": blurry, "noisy": noisy, "dark": dark, "bright": bright,
        "low_contrast": low_contrast, "blown": blown, "dull": dull,
        "cast": cast, "low_res": low_res,
        "score": score, "chips": chips, "suggestions": sug,
        "recommended": recommended,
        "quality_profile": quality_profile,
    }


def _upscale_classic(img, scale):
    factor = float(scale)
    cur = img
    while factor > 1.001:
        step = min(factor, 2.0)
        nw = int(round(cur.shape[1] * step))
        nh = int(round(cur.shape[0] * step))
        cur = cv2.resize(cur, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
        cur = _unsharp(cur, 0.22, 1.0)
        factor /= step
    return cur


def _finish(
    bgr, scale, clarity, highlights, vividness, skin=None,
    ai_used=False, smart_mode=False, info=None
):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0].astype(np.float32)
    k = math.sqrt(max(float(scale), 1.0))

    # Adapt clarity to measured photo quality instead of applying one fixed amount.
    info = info or {}
    if smart_mode and ai_used:
        c_scale = 0.46
        if info.get("portrait"):
            c_scale *= 0.90
        if info.get("noisy"):
            c_scale *= 0.78
        c_scale *= 1.0 + 0.12 * float(np.clip(info.get("blur_need", 0.0), 0.0, 1.0))
    else:
        c_scale = 0.36 if ai_used else 0.72
    c = (float(np.clip(clarity, 0, 100)) / 100.0) * c_scale

    if c > 0.01:
        # Keep the same multi-scale clarity treatment, but use in-place
        # arithmetic where possible to reduce peak temporary-array memory.
        b1 = cv2.GaussianBlur(L, (0, 0), 0.85 * k)
        b2 = cv2.GaussianBlur(L, (0, 0), 2.1 * k)
        b3 = cv2.GaussianBlur(L, (0, 0), 5.0 * k)
        detail = L - b1
        detail *= 0.75 * c
        band = b1 - b2
        band *= 0.45 * c
        detail += band
        del band
        band = b2 - b3
        band *= 0.22 * c
        detail += band
        del band, b1, b2, b3
        if skin is not None:
            detail *= (1.0 - 0.65 * skin)
        out = L + detail
        ker = np.ones((3, 3), np.uint8)
        lo = cv2.erode(L, ker)
        lo -= 6.0
        hi = cv2.dilate(L, ker)
        hi += 6.0
        L = np.minimum(np.maximum(out, lo), hi)
        del detail, out, lo, hi

    hl_scale = 0.60 if ai_used else 0.85
    if smart_mode and info.get("blown"):
        hl_scale *= 0.55
    hl = (float(np.clip(highlights, 0, 100)) / 100.0) * hl_scale
    if hl > 0.01:
        t = np.clip(L / 255.0, 0.0, 1.0)
        L = L + 255.0 * hl * 0.13 * 4.0 * t * t * (1.0 - t)

    lab[:, :, 0] = np.clip(L, 0, 255).astype(np.uint8)
    res = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    v = (float(np.clip(vividness, 0, 100)) / 100.0) * (0.65 if ai_used else 0.85)
    colored = _saturation(_vibrance(res, 0.58 * v), 1.0 + 0.08 * v)
    if skin is not None:
        m = (0.85 * skin)[:, :, None]
        colored = np.clip(
            colored.astype(np.float32) * (1 - m) + res.astype(np.float32) * m,
            0,
            255,
        ).astype(np.uint8)
    return colored


def _mode_smart(img, s, info, ai_will_run=False):
    if ai_will_run:
        # Avoid double-sharpening or harsh contrast before Real-ESRGAN.
        # A very light edge-preserving pass reduces visible grain before the
        # model can magnify it; the blend is intentionally restrained.
        if info.get("noisy"):
            filtered = cv2.bilateralFilter(img, 3, 18, 18)
            img = _blend(img, filtered, 0.18)
            del filtered
        if info.get("cast"):
            img = _gray_world(img, 0.35)
        if info.get("dark") and not info.get("blown"):
            img = _auto_brightness(img, target=126)
            img = _shadows_highlights(img, 0.25, 0.10)
        elif info.get("dark"):
            # Preserve clipped highlights and lift shadows locally instead.
            img = _shadows_highlights(img, 0.42, 0.30)
        return img

    noise_need = float(np.clip((info["noise"] - 2.0) / 6.0, 0, 1))
    img = _denoise(img, noise_need * (0.40 + 0.40 * s))
    if info["cast"]:
        img = _gray_world(img, 0.35 + 0.35 * s)
    if info["low_contrast"]:
        img = _auto_contrast(img, strength=0.45)
    img = _auto_brightness(img)
    img = _shadows_highlights(img, 0.25 + 0.35 * s, (0.12 + 0.22 * s) if info["blown"] else 0.08)
    img = _clahe(img, 0.70 + 0.70 * s)
    img = _vibrance(img, 0.18 + 0.24 * s)
    return _adaptive_smart_detail(img, info, s)


def _mode_ultra_clarity(img, s, info=None, ai_will_run=False):
    """Professional-grade restoration with an intentionally stronger clarity finish."""
    info = info or {}
    s = float(np.clip(s, 0.0, 1.0))
    need = float(np.clip(info.get("blur_need", _blur_need_quick(img)), 0.0, 1.0))

    if info.get("cast"):
        img = _gray_world(img, 0.34)
    if info.get("dark"):
        img = _auto_brightness(img, target=127)
        img = _shadows_highlights(img, 0.28, 0.09)

    if ai_will_run:
        # Keep the AI input clean; apply the stronger finish after super-resolution.
        return img

    # Professional-style fallback: gentle cleanup, tonal recovery, local contrast,
    # richer colour, then a stronger two-scale detail pass.
    denoise_amount = 0.06 + 0.08 * s
    if info.get("noisy"):
        denoise_amount *= 0.45
    img = _denoise(img, denoise_amount)
    img = _auto_contrast(img, strength=0.42)
    img = _clahe(img, 0.82 + 0.62 * s, grid=10)
    img = _vibrance(img, 0.18 + 0.22 * s)
    if info.get("dull"):
        img = _saturation(img, 1.04 + 0.08 * s)
    detail = 0.48 + 0.48 * s + 0.28 * need
    img = _unsharp(img, detail, 1.05)
    return _unsharp(img, 0.22 + 0.24 * s, 0.52)


def _fast_detail_finish(img, info, strength):
    """Fast, noise-aware luminance detail recovery with bounded edge changes.

    Uses only small OpenCV operations: no neural models, face cascades, or
    expensive non-local-means denoising. Portraits and noisy photos are treated
    conservatively to avoid crunchy skin, halos, and amplified grain.
    """
    info = info or {}
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    luminance = lab[:, :, 0].astype(np.float32)
    base = cv2.GaussianBlur(luminance, (0, 0), 0.95)
    residual = luminance - base

    try:
        noise = float(np.clip(info.get("noise", 0.0) or 0.0, 0.0, 24.0))
    except (TypeError, ValueError):
        noise = 0.0
    threshold = max(1.0, noise * 0.48)
    detail = np.sign(residual) * np.maximum(np.abs(residual) - threshold, 0.0)

    try:
        need = float(np.clip(info.get("blur_need", 0.35), 0.0, 1.0))
    except (TypeError, ValueError):
        need = 0.35
    amount = 0.28 + 0.34 * need + 0.12 * float(np.clip(strength, 0.0, 1.0))
    if info.get("portrait"):
        amount *= 0.72
    if info.get("noisy"):
        amount *= 0.62

    # Bound the luminance correction to suppress ringing and prevent grain
    # from becoming a false detail signal.
    luminance = np.clip(
        luminance + np.clip(detail, -8.0, 8.0) * amount, 0.0, 255.0
    )
    lab[:, :, 0] = luminance.astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def _mode_fast(img, s, info=None):
    """Lightweight adaptive OpenCV-only enhancement; never loads AI models."""
    info = info or {}
    try:
        need = float(np.clip(info.get("blur_need", _blur_need_quick(img)), 0.0, 1.0))
    except (TypeError, ValueError):
        need = _blur_need_quick(img)

    if info.get("noisy"):
        # Tiny edge-preserving cleanup only; Fast mode avoids NLM and AI.
        filtered = cv2.bilateralFilter(img, 3, 16, 16)
        img = _blend(img, filtered, 0.16)
        del filtered

    if info.get("cast"):
        img = _gray_world(img, 0.30)

    # Avoid stretching already well-balanced photos; correct flat images more.
    if info.get("low_contrast"):
        img = _auto_contrast(img, strength=0.38)
    else:
        img = _auto_contrast(img, low=0.8, high=99.2, strength=0.16)

    brightness = float(info.get("brightness", 128.0) or 128.0)
    if info.get("dark") or brightness < 112.0:
        img = _auto_brightness(img, target=126)
    elif info.get("bright") and not info.get("blown"):
        # A very small gamma reduction protects the overall tonal balance.
        img = _auto_brightness(img, target=124)

    shadow = 0.20 + 0.20 * float(np.clip(s, 0.0, 1.0))
    highlight = 0.20 if info.get("blown") else 0.08
    img = _shadows_highlights(img, shadow, highlight)

    clahe_clip = 0.48 + 0.42 * float(np.clip(s, 0.0, 1.0))
    if info.get("portrait"):
        clahe_clip *= 0.78
    if info.get("noisy"):
        clahe_clip *= 0.72
    img = _clahe(img, clahe_clip, grid=10)

    vibrance = 0.12 + 0.16 * float(np.clip(s, 0.0, 1.0))
    if info.get("dull"):
        vibrance += 0.06
    if info.get("portrait"):
        vibrance *= 0.82
    img = _vibrance(img, vibrance)

    return _fast_detail_finish(img, info, s)


def _mode_hd(img, s, info=None):
    need = info["blur_need"] if info else _blur_need_quick(img)
    img = _denoise(img, 0.24 * s)
    img = _auto_contrast(img, strength=0.45)
    img = _auto_brightness(img)
    img = _shadows_highlights(img, 0.28 + 0.30 * s, 0.16)
    img = _clahe(img, 0.85 + 0.85 * s)
    img = _vibrance(img, 0.22 + 0.26 * s)
    return _smart_sharpen(img, need, s)


def _mode_ultra_hd(img, s, info=None, ai_will_run=False):
    """Prepare clean input for AI, or provide a real OpenCV fallback when AI is unavailable."""
    info = info or {}
    if info.get("cast"):
        img = _gray_world(img, 0.35)
    if info.get("dark"):
        img = _auto_brightness(img, target=126)
        img = _shadows_highlights(img, 0.22, 0.10)

    if ai_will_run:
        # Keep pre-AI processing restrained; let Real-ESRGAN recover texture.
        return img

    # OpenCV-only fallback: this must visibly improve the image even when
    # ONNX Runtime or the model file is unavailable.
    need = float(info.get("blur_need", _blur_need_quick(img)))
    img = _denoise(img, 0.18 + 0.18 * s)
    img = _auto_contrast(img, strength=0.38)
    img = _clahe(img, 0.72 + 0.62 * s)
    img = _smart_sharpen(img, need, s)
    return img


def _mode_pro_ai(img, s, info=None, ai_will_run=False):
    """Professional AI pre-processing with a useful non-AI fallback."""
    info = info or {}
    if info.get("cast"):
        img = _gray_world(img, 0.35)
    if info.get("dark"):
        img = _auto_brightness(img, target=126)
        img = _shadows_highlights(img, 0.22, 0.10)

    if ai_will_run:
        return img

    # Stronger but edge-limited fallback; avoid pretending that it is AI.
    need = float(info.get("blur_need", _blur_need_quick(img)))
    img = _denoise(img, 0.24 + 0.20 * s)
    img = _auto_contrast(img, strength=0.48)
    img = _clahe(img, 0.82 + 0.68 * s)
    img = _smart_sharpen(img, min(1.0, need + 0.18), s)
    return img


def _professional_adaptive_strength(info, strength):
    """Scale Professional Enhancement strength to measured image needs and content."""
    info = info or {}
    profile = info.get("quality_profile") or {}
    issues = profile.get("issues", [])
    portrait = bool(info.get("portrait"))
    orientation = info.get("orientation", "square")
    noisy = bool(info.get("noisy"))
    needs_detail = bool(info.get("blurry") or info.get("compressed") or info.get("low_res"))

    # Landscapes retain a little more texture enhancement; portraits and clean
    # images use more conservative processing to avoid synthetic-looking detail.
    factor = 1.0 if needs_detail else (0.82 if orientation == "landscape" else 0.72)
    if noisy:
        factor *= 0.82
    if portrait:
        factor *= 0.88
    if info.get("archival_candidate"):
        factor *= 0.82
    return float(np.clip(float(strength) * factor, 0.35, 1.0))


def _mode_professional(img, s, info=None, ai_will_run=False):
    """Prepare a clean, natural input for the dedicated Professional Enhancement mode."""
    info = info or {}
    if info.get("cast"):
        img = _gray_world(img, 0.30)
    if info.get("dark"):
        img = _auto_brightness(img, target=126)
        img = _shadows_highlights(img, 0.20, 0.08)

    adaptive_s = float(np.clip(s, 0.0, 1.0))
    if ai_will_run:
        # Let Real-ESRGAN recover detail; avoid aggressive pre-sharpening.
        return img

    # Honest OpenCV fallback when the AI runtime/model is unavailable.
    need = float(np.clip(info.get("blur_need", _blur_need_quick(img)), 0.0, 1.0))
    denoise_amount = 0.16 + 0.12 * adaptive_s
    if info.get("noisy"):
        denoise_amount += 0.10
    img = _denoise(img, denoise_amount)
    img = _auto_contrast(img, strength=0.38)
    img = _clahe(img, 0.68 + 0.48 * adaptive_s)
    sharpen = 0.26 + 0.26 * need + 0.08 * adaptive_s
    if info.get("portrait"):
        sharpen *= 0.68
    return _unsharp(img, sharpen, 1.0)


def _professional_color_detail(img, info, strength):
    """Professional post-AI finish with bounded detail and natural colour."""
    info = info or {}
    s = float(np.clip(strength, 0.0, 1.0))
    adaptive_s = float(np.clip(strength, 0.0, 1.0))
    if info.get("low_contrast"):
        img = _auto_contrast(img, strength=0.26)
        # Apply local contrast only when analysis found a genuine contrast
        # problem. Repeated CLAHE on already-clear faces or noisy photos can
        # exaggerate pores, grain, and edge halos after AI upscaling.
        clahe_clip = 0.30 if info.get("portrait") or info.get("noisy") else 0.40
        img = _clahe(img, clip=clahe_clip, grid=10)
    img = _vibrance(img, 0.14 + 0.12 * adaptive_s)
    if info.get("dull"):
        img = _saturation(img, 1.03 + 0.05 * adaptive_s)
    need = float(np.clip(info.get("blur_need", 0.35), 0.0, 1.0))
    # Portraits and noisy photos receive less final sharpening to reduce skin
    # texture exaggeration, ringing and artificial edge halos.
    detail = 0.08 + 0.10 * need + 0.025 * adaptive_s
    if info.get("portrait"):
        detail *= 0.58
    if info.get("noisy"):
        detail *= 0.78
    return _unsharp(img, detail, 1.0)


def _ultra_clarity_preclean(img, info):
    """Light edge-preserving cleanup for noisy/compressed Ultra Clarity inputs."""
    info = info or {}
    noise = float(np.clip(info.get("noise", 0.0) or 0.0, 0.0, 30.0))
    if not (info.get("noisy") or info.get("compressed") or noise >= 5.0):
        return img
    # A small bilateral pass suppresses block/grain noise while retaining strong
    # edges; intentionally avoid heavy non-local means on laptop CPUs.
    sigma_color = float(np.clip(9.0 + noise * 0.65, 10.0, 25.0))
    return cv2.bilateralFilter(img, d=5, sigmaColor=sigma_color, sigmaSpace=4)


def _ultra_clarity_detail_profile(info, strength):
    """Choose restrained Ultra-only detail recovery from blur, noise and portrait cues."""
    info = info or {}
    s = float(np.clip(strength, 0.0, 1.0))
    blur_need = float(np.clip(info.get("blur_need", 0.35) or 0.0, 0.0, 1.0))
    detail_gain = 0.88 + 0.30 * blur_need
    fine_amount = (0.62 + 0.22 * s) * detail_gain
    mid_amount = (0.30 + 0.12 * s) * (0.90 + 0.24 * blur_need)
    final_sharp = 0.12 + 0.16 * blur_need + 0.06 * s
    if info.get("portrait"):
        fine_amount *= 0.78
        mid_amount *= 0.82
        final_sharp *= 0.82
    if info.get("noisy"):
        fine_amount *= 0.58
        mid_amount *= 0.72
        final_sharp *= 0.72
    return (
        float(np.clip(fine_amount, 0.0, 1.0)),
        float(np.clip(mid_amount, 0.0, 0.75)),
        float(np.clip(final_sharp, 0.08, 0.32)),
    )


def _ultra_luma_sharpen(img, amount, radius=0.72, noise_sigma=0.0):
    """Apply bounded, noise-aware sharpening to luminance only for Ultra Clarity."""
    amount = float(np.clip(amount, 0.0, 0.32))
    if amount <= 0.0:
        return img
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    luminance = lab[:, :, 0].astype(np.float32)
    softened = cv2.GaussianBlur(luminance, (0, 0), radius)
    residual = luminance - softened
    # Ignore weak fluctuations likely to be sensor/compression noise, then
    # cap the remaining correction to prevent bright/dark ringing at edges.
    threshold = max(1.0, float(np.clip(noise_sigma, 0.0, 24.0)) * 0.35)
    detail = np.sign(residual) * np.maximum(np.abs(residual) - threshold, 0.0)
    correction = np.clip(detail, -10.0, 10.0) * amount
    lab[:, :, 0] = np.clip(luminance + correction, 0.0, 255.0).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def _ultra_clarity_finish(img, info, strength):
    """Natural high-clarity finish used only by Ultra Clarity after AI upscaling."""
    info = info or {}
    s = float(np.clip(strength, 0.0, 1.0))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    median_luma = float(np.median(gray))
    highlight_clip = float((gray >= 250).mean())

    # Recover dim midtones while protecting already-bright or clipped areas.
    if median_luma < 112.0 and highlight_clip < 0.025:
        img = _auto_brightness(img, target=121 if median_luma < 88 else 118)
        img = _shadows_highlights(img, shadow=0.24 + 0.08 * s, highlight=0.12)
    elif median_luma > 166.0 or highlight_clip >= 0.025:
        img = _shadows_highlights(img, shadow=0.10, highlight=0.24)

    if info.get("low_contrast"):
        img = _auto_contrast(img, strength=0.30)

    # Mild local contrast; reduce it on faces and noisy images to avoid harsh pores.
    local_contrast = 0.48 if (info.get("portrait") or info.get("noisy")) else 0.62
    img = _clahe(img, clip=local_contrast, grid=10)

    # Restore muted colours gently; do not oversaturate already vivid photos.
    vibrance = 0.16 + 0.10 * s
    if info.get("portrait"):
        vibrance *= 0.88
    img = _vibrance(img, vibrance)
    if info.get("dull"):
        img = _saturation(img, 1.035 + 0.045 * s)

    # Multi-scale luminance detail recovery: a fine layer restores small edges
    # while a softer layer helps mid-sized structures remain defined after SR.
    # Both layers are thresholded to avoid turning sensor grain into "detail".
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    luminance = lab[:, :, 0].astype(np.float32)
    fine_base = cv2.GaussianBlur(luminance, (0, 0), 0.70)
    mid_base = cv2.GaussianBlur(luminance, (0, 0), 1.45)
    fine_residual = luminance - fine_base
    mid_residual = fine_base - mid_base
    noise = float(np.clip(info.get("noise", 0.0) or 0.0, 0.0, 24.0))
    fine_threshold = max(1.2, noise * 0.48)
    mid_threshold = max(1.0, noise * 0.30)
    fine_detail = np.sign(fine_residual) * np.maximum(
        np.abs(fine_residual) - fine_threshold, 0.0
    )
    mid_detail = np.sign(mid_residual) * np.maximum(
        np.abs(mid_residual) - mid_threshold, 0.0
    )
    fine_amount, mid_amount, final_sharp = _ultra_clarity_detail_profile(info, s)
    recovered_detail = (
        np.clip(fine_detail, -9.0, 9.0) * fine_amount
        + np.clip(mid_detail, -7.0, 7.0) * mid_amount
    )
    luminance = np.clip(luminance + recovered_detail, 0.0, 255.0)
    lab[:, :, 0] = luminance.astype(np.uint8)
    img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    # Luminance-only sharpening avoids coloured halos around high-contrast edges.
    return _ultra_luma_sharpen(img, final_sharp, 0.72, noise_sigma=noise)


def _smart_clarity_finish(img, info, strength):
    """Fast, restrained Ultra-inspired detail finish for Smart Auto (OpenCV only)."""
    info = info or {}
    s = float(np.clip(strength, 0.0, 1.0))

    # Recover midtone visibility without lifting already-bright or clipped areas.
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    median_luma = float(np.median(gray))
    highlight_clip = float((gray >= 250).mean())
    if median_luma < 108.0 and highlight_clip < 0.025:
        img = _shadows_highlights(img, 0.14 + 0.08 * s, 0.08)
    elif median_luma > 168.0 or highlight_clip >= 0.025:
        img = _shadows_highlights(img, 0.06, 0.16)

    # Thresholded luminance detail adds definition without strongly amplifying grain.
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    luminance = lab[:, :, 0].astype(np.float32)
    base = cv2.GaussianBlur(luminance, (0, 0), 1.05)
    residual = luminance - base
    noise = float(np.clip(info.get("noise", 0.0) or 0.0, 0.0, 24.0))
    threshold = max(1.2, noise * 0.45)
    detail = np.sign(residual) * np.maximum(np.abs(residual) - threshold, 0.0)
    amount = 0.42 + 0.20 * s
    if info.get("portrait"):
        amount *= 0.78
    if info.get("noisy"):
        amount *= 0.62
    luminance = np.clip(
        luminance + np.clip(detail, -9.0, 9.0) * amount, 0.0, 255.0
    )
    lab[:, :, 0] = luminance.astype(np.uint8)
    img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    edge_amount = 0.10 + 0.06 * s
    if info.get("portrait"):
        edge_amount *= 0.78
    if info.get("noisy"):
        edge_amount *= 0.65
    return _unsharp(img, edge_amount, 0.85)


def _mode_ai_fallback(img, s, info, mode):
    """Apply natural local restoration when a requested AI model fails at runtime."""
    info = info or {}
    need = float(info.get("blur_need", _blur_need_quick(img)))
    if mode == config.SMART_MODE:
        img = _denoise(img, 0.16 + 0.16 * s)
        if info.get("low_contrast"):
            img = _auto_contrast(img, strength=0.40)
        img = _auto_brightness(img)
        img = _shadows_highlights(img, 0.28 + 0.25 * s, 0.10)
        img = _clahe(img, 0.70 + 0.55 * s)
        img = _vibrance(img, 0.16 + 0.18 * s)
        return _smart_sharpen(img, need, s)
    if mode == config.ULTRA_CLARITY_MODE:
        return _mode_ultra_clarity(img, s, info, ai_will_run=False)
    if mode == "Ultra HD Enhancement":
        return _mode_ultra_hd(img, s, info, ai_will_run=False)
    if mode == "Professional AI Restoration":
        return _mode_pro_ai(img, s, info, ai_will_run=False)
    if mode == config.PROFESSIONAL_MODE:
        return _mode_professional(img, s, info, ai_will_run=False)
    return _smart_sharpen(img, need, s)


def _remini_color_detail(img, info, strength):
    """Balanced post-AI polish: natural contrast, colour and restrained edge clarity."""
    info = info or {}
    s = float(np.clip(strength, 0.0, 1.0))

    if info.get("low_contrast"):
        img = _auto_contrast(img, strength=0.28)

    # Mild local contrast reveals texture without creating hard HDR halos.
    img = _clahe(img, clip=0.38, grid=10)

    # Lift muted colours more than already-saturated colours.
    img = _vibrance(img, 0.14 + 0.14 * s)
    if info.get("dull"):
        img = _saturation(img, 1.03 + 0.07 * s)

    # A small final edge pass helps fine details read clearly after upscaling.
    # Keep the amount bounded to protect skin and avoid crunchy outlines.
    need = float(np.clip(info.get("blur_need", 0.35), 0.0, 1.0))
    # Keep AI finishing deliberately restrained: Real-ESRGAN has already
    # synthesized edges, so a strong second sharpen can create halos and
    # make skin texture look artificial. The user's clarity control remains active.
    detail = 0.08 + 0.12 * need + 0.035 * s
    if info.get("portrait"):
        detail *= 0.75
    if info.get("noisy"):
        detail *= 0.65
    return _unsharp(img, detail, 1.0)


def _mode_portrait(img, s, info=None):
    img = _denoise(img, 0.22 * s)
    img = _auto_brightness(img, target=128)
    img = _shadows_highlights(img, 0.32 + 0.25 * s, 0.14)
    img = _clahe(img, 0.60 + 0.55 * s)
    img = _vibrance(img, 0.18 + 0.20 * s)
    return _unsharp(img, 0.24 + 0.36 * s, 1.1)


def _mode_old_photo(img, s, info=None):
    img = _remove_specks(img, 0.4 + 0.45 * s)
    img = _denoise(img, 0.45 * s)
    img = _gray_world(img, 0.55 + 0.30 * s)
    img = _auto_contrast(img, 0.5, 99.5, strength=0.65)
    img = _auto_brightness(img)
    img = _clahe(img, 0.95 + 0.85 * s)
    return _unsharp(img, 0.40 + 0.70 * s, 1.25)


def _mode_sharpen(img, s, info=None):
    img = _denoise(img, 0.2 * s)
    img = _unsharp(img, 0.45 + 1.1 * s, 1.5)
    img = _unsharp(img, 0.22 + 0.45 * s, 0.6)
    return _clahe(img, 0.65 + 0.65 * s)


def _mode_denoise(img, s, info=None):
    img = _denoise(img, 0.4 + 0.55 * s)
    img = _auto_brightness(img)
    return _unsharp(img, 0.25 + 0.3 * s, 1.0)


def _mode_colorful(img, s, info=None):
    img = _denoise(img, 0.2 * s)
    img = _auto_contrast(img, strength=0.45)
    img = _clahe(img, 0.80 + 0.75 * s)
    img = _saturation(img, 1.12 + 0.42 * s)
    return _unsharp(img, 0.30 + 0.40 * s, 1.2)


def _blur_need_quick(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    r = 720.0 / max(h, w)
    if r < 1:
        gray = cv2.resize(gray, None, fx=r, fy=r, interpolation=cv2.INTER_AREA)
    return float(np.clip((250.0 - cv2.Laplacian(gray, cv2.CV_64F).var()) / 250.0, 0.0, 1.0))


def ultra_should_deblur(info):
    """Run the slow NAFNet stage only on genuinely severe blur, not mild softness."""
    info = info or {}
    try:
        sharpness = float(info.get("sharp", 999.0))
    except (TypeError, ValueError):
        sharpness = 999.0
    try:
        blur_need = float(np.clip(info.get("blur_need", 0.0), 0.0, 1.0))
    except (TypeError, ValueError):
        blur_need = 0.0
    # The general AI upscaler handles ordinary softness. NAFNet is reserved
    # for severe blur because it adds a second full CPU inference stage.
    return bool(info.get("very_blurry")) or (
        sharpness < 35.0 and blur_need >= 0.82
    )


_MODE_FUNCTIONS = {
    config.ULTRA_CLARITY_MODE: _mode_ultra_clarity,
    "Fast Enhancement": _mode_fast,
    "HD Enhancement": _mode_hd,
    "Ultra HD Enhancement": _mode_ultra_hd,
    "Professional AI Restoration": _mode_pro_ai,
    config.PROFESSIONAL_MODE: _mode_professional,
    "Portrait Enhancement": _mode_portrait,
    "Old Photo Restoration": _mode_old_photo,
    "Auto Enhance": _mode_hd,
    "Sharpen (Blurry photo)": _mode_sharpen,
    "Denoise (Noisy photo)": _mode_denoise,
    "Old Photo Restore": _mode_old_photo,
    "Portrait Boost": _mode_portrait,
    "Colorful Pop": _mode_colorful,
}


def enhance_image(
    img,
    mode=None,
    strength=60,
    scale=1.0,
    face_fix=False,
    highlights=50,
    vividness=50,
    clarity=60,
    face_glow=0,
    face_light=0,
    info=None,
    upscaler=None,
):
    mode = mode or config.SMART_MODE
    s = float(np.clip(strength, 0, 100)) / 100.0
    bgr = _pil_to_cv(img)

    if info is None:
        info = analyze_image(img)
    if mode == config.PROFESSIONAL_MODE:
        s = _professional_adaptive_strength(info, s)
    elif mode == config.ULTRA_CLARITY_MODE:
        s = float(np.clip(s * 1.12, 0.0, 1.0))

    is_fast = mode == "Fast Enhancement"
    is_ai_mode = upscaler is not None and not is_fast

    if is_ai_mode and mode in ("Ultra HD Enhancement", "Professional AI Restoration", config.PROFESSIONAL_MODE, config.ULTRA_CLARITY_MODE):
        bgr = _MODE_FUNCTIONS[mode](bgr, s, info, ai_will_run=True)
    elif mode == config.SMART_MODE:
        bgr = _mode_smart(bgr, s, info, ai_will_run=is_ai_mode)
        clarity = clarity * (0.55 + 0.45 * info["blur_need"] + 0.15)
    else:
        fn = _MODE_FUNCTIONS.get(mode, _mode_hd)
        bgr = fn(bgr, s, info)

    is_portrait_mode = mode in ("Portrait Enhancement", "Portrait Boost")
    faces_found = 0

    if not is_fast and not is_ai_mode and face_fix:
        faces = _detect_faces(bgr)
        smooth = (0.07 + 0.14 * s) if is_portrait_mode else (0.03 + 0.06 * s)
        bgr, faces_found = _enhance_faces(bgr, faces, smooth=smooth, sharp=0.28 + 0.32 * s)
        bgr = _face_glow(bgr, face_glow / 100.0, faces)

    ai_used, ai_error = False, None
    # Keep one bounded copy of the input for uniform source-texture recovery
    # after Smart AI upscaling; this protects background detail as well as faces.
    smart_texture_source = (
        bgr.copy()
        if mode in (config.SMART_MODE, config.ULTRA_CLARITY_MODE) and upscaler is not None
        else None
    )
    if mode == config.ULTRA_CLARITY_MODE:
        bgr = _ultra_clarity_preclean(bgr, info)

    if not is_fast and upscaler is not None:
        try:
            bgr = upscaler(bgr, float(scale))
            ai_used = True
            if mode in (config.SMART_MODE, config.ULTRA_CLARITY_MODE) and smart_texture_source is not None:
                if mode == config.ULTRA_CLARITY_MODE:
                    # Restore genuine source texture without re-amplifying grain.
                    texture_strength = 0.18 if info.get("noisy") else 0.30
                else:
                    texture_strength = 0.20 if info.get("noisy") else 0.30
                bgr = _restore_source_texture(
                    smart_texture_source,
                    bgr,
                    strength=texture_strength,
                    noise_sigma=float(info.get("noise", 0.0) or 0.0),
                )
            smart_texture_source = None
        except Exception as e:
            ai_error = str(e)
            # The AI path intentionally uses light pre-processing. If model
            # loading/inference fails, complete the enhancement with a genuine
            # OpenCV restoration pass rather than returning a nearly unchanged image.
            bgr = _mode_ai_fallback(bgr, s, info, mode)
            if scale > 1.001:
                bgr = _upscale_classic(bgr, scale)
            elif scale < 0.999:
                height, width = bgr.shape[:2]
                bgr = cv2.resize(
                    bgr,
                    (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
                    interpolation=cv2.INTER_AREA,
                )
    elif scale > 1.001:
        bgr = _upscale_classic(bgr, scale)
    elif scale < 0.999:
        height, width = bgr.shape[:2]
        bgr = cv2.resize(
            bgr,
            (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
            interpolation=cv2.INTER_AREA,
        )

    # Post-AI polish uses restrained tone, colour and edge adjustments.
    # Face reconstruction is not performed here, but AI super-resolution can
    # still synthesize or alter fine facial details; identity is not guaranteed.
    if ai_used:
        if mode == config.ULTRA_CLARITY_MODE:
            # Dedicated Remini/Wink-inspired finish: balanced exposure, richer
            # natural colour and thresholded full-frame detail recovery.
            bgr = _ultra_clarity_finish(bgr, info, s)
            clarity = min(100.0, float(clarity) * 1.25)
        elif mode == config.SMART_MODE:
            # Smart Enhancement finishing: gently open dark midtones, retain
            # highlight detail, and add restrained local contrast after AI.
            # This brightens the photograph overall without bleaching skin.
            brightness = float(info.get("brightness", 128.0))
            if (info.get("dark") or brightness < 112.0) and not info.get("blown"):
                # Gamma lift is avoided when highlights are already clipped;
                # local shadow recovery below then protects the bright regions.
                target = 128 if brightness < 88.0 else 124
                bgr = _auto_brightness(bgr, target=target)
            shadow_amount = 0.42 if info.get("dark") else 0.22
            highlight_amount = 0.35 if info.get("blown") else 0.075
            bgr = _shadows_highlights(
                bgr, shadow_amount + 0.08 * s, highlight_amount
            )
            # Reduce local contrast on portraits and grainy photos.
            clahe_clip = 0.30 if (info.get("portrait") or info.get("noisy")) else 0.42
            bgr = _clahe(bgr, clip=clahe_clip, grid=10)
            color_amount = 0.08 + 0.08 * s
            if info.get("dull"):
                color_amount += 0.04
            if info.get("portrait"):
                color_amount *= 0.82
            bgr = _vibrance(bgr, color_amount)
            bgr = _remini_color_detail(bgr, info, s)
        else:
            bgr = _shadows_highlights(bgr, 0.18 + 0.15 * s, 0.10)
            if mode == config.PROFESSIONAL_MODE:
                bgr = _professional_color_detail(bgr, info, s)
            else:
                bgr = _remini_color_detail(bgr, info, s)

    if is_fast:
        # Fast mode already applies its own adaptive detail pass above; keep
        # the shared finishing pass lighter to avoid double-sharpening.
        bgr = _finish(bgr, scale, clarity * 0.36, highlights, vividness, skin=None, ai_used=False)
    else:
        skin = _skin_mask(bgr) if face_fix else None
        bgr = _finish(
            bgr, scale, clarity, highlights, vividness,
            skin=skin, ai_used=ai_used, smart_mode=(mode == config.SMART_MODE),
            info=info,
        )
        if face_fix and face_light > 0:
            bgr = _face_light_after(bgr, face_light / 100.0, skin=skin)

    # Smart Auto gets a lightweight Ultra-inspired clarity pass without AI inference.
    if mode == config.SMART_MODE:
        bgr = _smart_clarity_finish(bgr, info, s)
        # Smart Auto only: correct exposure, protect bright highlights and
        # add natural midtone contrast without crushing shadows.
        if s > 0:
            bgr = _smart_auto_tone_finish(bgr, strength=s, info=info)
            bgr = _vibrance(bgr, 0.06 + 0.06 * s)

            # Add a gentle global saturation lift after Smart Auto enhancement.
            # Adapt the boost to the existing colour level so vivid photos do
            # not become oversaturated; portraits receive a softer adjustment.
            hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
            mean_saturation = float(hsv[:, :, 1].mean())
            del hsv
            if mean_saturation >= 150.0:
                saturation_boost = 1.025 + 0.015 * s
            elif mean_saturation >= 115.0:
                saturation_boost = 1.05 + 0.02 * s
            else:
                saturation_boost = 1.10 + 0.035 * s
            if info.get("portrait"):
                saturation_boost = 1.0 + (saturation_boost - 1.0) * 0.72
            bgr = _saturation(bgr, saturation_boost)
            # Smart Auto only: gently brighten detected faces, not the whole photo.
            bgr = _smart_auto_face_brightness(bgr, strength=1.0)

    out = _cv_to_pil(bgr)
    report = {
        "mode": mode,
        "ai_used": ai_used,
        "ai_error": ai_error,
        "faces": faces_found,
        "size": out.size,
    }
    return out, report