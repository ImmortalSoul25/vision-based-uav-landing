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


def segment_by_surroundings(image: np.ndarray) -> tuple[np.ndarray, dict]:
    """Find strips less green than flanking vegetation, using image pixels only."""
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
            or image.ndim != 3 or image.shape[2] != 3 or image.size == 0):
        raise ValueError("Expected a nonempty BGR image")
    b, g, r = cv2.split(image.astype(np.float32))
    index = (2 * g - b - r) / np.maximum(b + g + r, 1)
    h, w = index.shape
    margin = max(1, w // 8)
    left = np.median(index[2 * h // 3:, :margin])
    right = np.median(index[2 * h // 3:, -margin:])
    background = min(left, right)
    # Require vegetation on both sides. Reject blue sky and weak contrast.
    candidate = (index < 0.72 * background) & (b <= g + 5) & (background > 0.08)
    raw = candidate.astype(np.uint8) * 255
    mask = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return mask, {"raw_mask": raw, "mask": mask, "background_index": float(background)}
