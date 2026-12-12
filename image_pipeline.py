"""Image loading and resolution helpers for NEXORA.

The uploaded original is kept at its EXIF-corrected full resolution. Separate
copies are created for UI preview and the existing bounded processing pipeline.
"""
from PIL import Image, ImageOps

import config


_SUPPORTED_FORMATS = {"JPEG", "JPG", "PNG", "WEBP", "MPO"}


def load_original_image(file) -> Image.Image:
    """Decode an upload at its original dimensions and return an independent RGB image."""
    try:
        file.seek(0)
    except Exception:
        pass

    with Image.open(file) as source:
        fmt = (source.format or "").upper()
        if fmt and fmt not in _SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported format ({fmt}). Please upload PNG, JPG, JPEG, or WEBP."
            )

        # Apply camera orientation before retaining dimensions or making previews.
        oriented = ImageOps.exif_transpose(source)
        oriented.load()
        return oriented.convert("RGB").copy()


def _bounded_copy(image: Image.Image, max_side: int) -> Image.Image:
    """Create an independent, aspect-ratio-preserving copy within max_side."""
    if not isinstance(image, Image.Image):
        raise TypeError("Expected a PIL image.")

    max_side = int(max_side)
    if max_side < 1:
        raise ValueError("Maximum image side must be at least 1 pixel.")

    if max(image.size) <= max_side:
        return image.copy()

    # Resize directly from the original instead of first duplicating a huge
    # full-resolution image in RAM.
    return ImageOps.contain(
        image,
        (max_side, max_side),
        method=Image.Resampling.LANCZOS,
    )


def create_preview_image(original: Image.Image) -> Image.Image:
    """Create a lightweight UI preview without modifying the original."""
    return _bounded_copy(original, config.PREVIEW_MAX_SIDE)


def create_processing_image(original: Image.Image) -> Image.Image:
    """Create the bounded working copy used by the current enhancement pipeline."""
    return _bounded_copy(original, config.PROCESSING_MAX_SIDE)
