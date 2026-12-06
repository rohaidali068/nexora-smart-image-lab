
import cv2
import numpy as np


def smart_auto_enhance(image):
    """
    NEXORA Smart Auto Enhancement Engine
    Input: RGB NumPy image
    Output: Enhanced RGB NumPy image
    """

    # Convert RGB to BGR for OpenCV
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    # 1. Noise Reduction
    denoised = cv2.fastNlMeansDenoisingColored(
        bgr,
        None,
        5,
        5,
        7,
        21
    )

    # 2. Improve brightness and contrast
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)

    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced_l = clahe.apply(l)

    enhanced = cv2.merge((enhanced_l, a, b))

    enhanced = cv2.cvtColor(
        enhanced,
        cv2.COLOR_LAB2BGR
    )

    # 3. Sharpening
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

    # 4. Convert back to RGB
    result = cv2.cvtColor(
        sharpened,
        cv2.COLOR_BGR2RGB
    )

    return result
