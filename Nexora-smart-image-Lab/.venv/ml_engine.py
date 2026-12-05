
import cv2
import numpy as np


# ==========================================
# 1. SMART AUTO ENHANCEMENT
# ==========================================

def smart_auto_enhance(image):
    """
    NEXORA Smart Auto Enhancement Engine.
    Input: RGB NumPy image.
    Output: Enhanced RGB NumPy image.
    """

    # Convert RGB to BGR
    bgr = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2BGR
    )

    # Noise Reduction
    denoised = cv2.fastNlMeansDenoisingColored(
        bgr,
        None,
        5,
        5,
        7,
        21
    )

    # Brightness and Contrast Enhancement
    lab = cv2.cvtColor(
        denoised,
        cv2.COLOR_BGR2LAB
    )

    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced_l = clahe.apply(l)

    enhanced = cv2.merge(
        (enhanced_l, a, b)
    )

    enhanced = cv2.cvtColor(
        enhanced,
        cv2.COLOR_LAB2BGR
    )

    # Image Sharpening
    blurred = cv2.GaussianBlur(
        enhanced,
        (0, 0),
        2
    )

    sharpened = cv2.addWeighted(
        enhanced,
        1.5,
        blurred,
        -0.5,
        0
    )

    # Convert back to RGB
    result = cv2.cvtColor(
        sharpened,
        cv2.COLOR_BGR2RGB
    )

    return result


# ==========================================
# 2. DETAIL RECOVERY
# ==========================================

def recover_image_details(image):
    """
    NEXORA Detail Recovery Engine.
    Improves perceived image sharpness.
    """

    bgr = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2BGR
    )

    # Noise Reduction
    denoised = cv2.fastNlMeansDenoisingColored(
        bgr,
        None,
        4,
        4,
        7,
        21
    )

    # Sharpening
    gaussian = cv2.GaussianBlur(
        denoised,
        (0, 0),
        2
    )

    recovered = cv2.addWeighted(
        denoised,
        2.0,
        gaussian,
        -1.0,
        0
    )

    # Prevent invalid pixel values
    recovered = np.clip(
        recovered,
        0,
        255
    ).astype(np.uint8)

    # Convert back to RGB
    result = cv2.cvtColor(
        recovered,
        cv2.COLOR_BGR2RGB
    )

    return result


# ==========================================
# 3. BLUR DETECTION
# ==========================================

def detect_blur(image):
    """
    NEXORA Blur Detection.
    Estimates image sharpness using Laplacian variance.
    """

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2GRAY
    )

    score = cv2.Laplacian(
        gray,
        cv2.CV_64F
    ).var()

    if score < 50:

        status = "Very Blurry"

    elif score < 100:

        status = "Moderately Blurry"

    else:

        status = "Sharp Image"

    return float(score), status
