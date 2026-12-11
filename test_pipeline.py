"""
NEXORA Smart Image Lab - test_pipeline.py
Verifies Stage 1 (Real-ESRGAN) and Stage 2 (YuNet + GFPGAN / CodeFormer)
on a real photograph and saves outputs separately for visual inspection.

Run:
    python test_pipeline.py path\to\portrait.jpg
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

import config
import ml_engine


def main():
    if len(sys.argv) < 2:
        print("Usage: python test_pipeline.py <image_path> [GFPGAN|CodeFormer]")
        sys.exit(1)

    img_path = Path(sys.argv[1])
    if not img_path.exists():
        print("Image not found:", img_path)
        sys.exit(1)

    face_choice = "CodeFormer (Identity Fidelity)" if (len(sys.argv) > 2 and "code" in sys.argv[2].lower()) else "GFPGAN v1.4"

    pil = ImageOps.exif_transpose(Image.open(img_path)).convert("RGB")
    pil.thumbnail((config.MAX_INPUT_SIDE, config.MAX_INPUT_SIDE), Image.LANCZOS)
    bgr = np.array(pil)[:, :, ::-1].copy()

    out_dir = config.BASE_DIR / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / "test_original.png"), bgr)
    print(f"Input size: {bgr.shape[1]}x{bgr.shape[0]}")

    # Stage 1: Real-ESRGAN (2x)
    s1_bgr, s1_meta = ml_engine.ml_upscale_detailed(bgr, scale=2.0, face_restore=False)
    cv2.imwrite(str(out_dir / "test_stage1_esrgan.png"), s1_bgr)
    print("Stage 1:", s1_meta)

    # Stage 1 + Stage 2: Real-ESRGAN + Face Restoration
    if ml_engine.face_model_ready(face_choice):
        s2_bgr, s2_meta = ml_engine.ml_upscale_detailed(
            bgr,
            scale=2.0,
            face_restore=True,
            face_strength=0.75,
            face_model=face_choice,
            fidelity=0.70,
        )
        cv2.imwrite(str(out_dir / "test_stage2_face.png"), s2_bgr)
        print("Stage 1 + Stage 2:", s2_meta)
    else:
        print(f"Face model ({face_choice}) not installed yet. Run:")
        print("  python ml_engine.py --gfpgan   OR   python ml_engine.py --codeformer")


if __name__ == "__main__":
    main()