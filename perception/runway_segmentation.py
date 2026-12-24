import cv2
import numpy as np


def segment_runway(
    image,
    max_saturation=40,
    min_value=40,
    kernel_size=3
):
    """
    Segment neutral-coloured runway surfaces.

    Returns:
        mask: Binary segmentation mask.
        debug: Intermediate processing outputs.
    """

    if image is None or image.size == 0:
        raise ValueError("Empty input image")

    if not 0 <= max_saturation <= 255:
        raise ValueError("Invalid saturation threshold")

    if not 0 <= min_value <= 255:
        raise ValueError("Invalid value threshold")

    if kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError("Kernel size must be positive and odd")

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    lower = np.array([
        0, 0, min_value
    ], dtype=np.uint8)

    upper = np.array([
        179, max_saturation, 255
    ], dtype=np.uint8)

    raw_mask = cv2.inRange(
        hsv,
        lower,
        upper
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (kernel_size, kernel_size)
    )

    mask = cv2.morphologyEx(
        raw_mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    debug = {
        "hsv": hsv,
        "saturation": hsv[:, :, 1],
        "raw_mask": raw_mask,
        "mask": mask
    }

    return mask, debug