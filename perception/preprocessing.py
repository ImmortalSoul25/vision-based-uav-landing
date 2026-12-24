import cv2
import numpy as np


def to_grayscale(image):
    """Convert a BGR image to grayscale."""

    if image is None or image.size == 0:
        raise ValueError("Input image is empty")

    if image.dtype != np.uint8:
        raise ValueError("Expected uint8 image")

    # Already grayscale
    if image.ndim == 2:
        return image.copy()

    # BGR colour image
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

    raise ValueError("Unsupported image format")


def gaussian_smoothing(
    gray,
    kernel_size=5,
    sigma=0
):
    """Reduce noise using Gaussian smoothing."""

    if kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError(
            "Kernel size must be a positive odd integer"
        )

    if sigma < 0:
        raise ValueError("Sigma cannot be negative")

    return cv2.GaussianBlur(
        gray,
        (kernel_size, kernel_size),
        sigmaX=sigma
    )


def preprocess_image(
    image,
    kernel_size=5,
    sigma=0
):
    """Convert an image to grayscale and smooth it."""

    gray = to_grayscale(image)

    blurred = gaussian_smoothing(
        gray,
        kernel_size=kernel_size,
        sigma=sigma
    )

    return gray, blurred
