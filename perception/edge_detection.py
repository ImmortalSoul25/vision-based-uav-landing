import cv2
import numpy as np
from pathlib import Path

from perception.preprocessing import preprocess_image


def calculate_gradients(gray):
    """
    Calculate Sobel gradients for analysis.

    Returns
    -------
    gx : horizontal intensity derivative
    gy : vertical intensity derivative
    magnitude : gradient strength
    direction : gradient angle in radians
    """

    gx = cv2.Sobel(
        gray,
        cv2.CV_64F,
        1, 0,
        ksize=3
    )

    gy = cv2.Sobel(
        gray,
        cv2.CV_64F,
        0, 1,
        ksize=3
    )

    magnitude = np.hypot(gx, gy)

    direction = np.arctan2(gy, gx)

    return gx, gy, magnitude, direction


def detect_edges(
    image,
    low_threshold=50,
    high_threshold=150,
    kernel_size=5
):
    """
    Detect edges using Gaussian smoothing and Canny.

    Parameters
    ----------
    image : np.ndarray
        Input BGR or grayscale image.

    low_threshold : float
        Lower Canny gradient threshold.

    high_threshold : float
        Upper Canny gradient threshold.

    kernel_size : int
        Gaussian smoothing kernel size.

    Returns
    -------
    edges : np.ndarray
        Binary edge map.

    debug : dict
        Intermediate preprocessing results.
    """

    if not (
        0 <= low_threshold < high_threshold
    ):
        raise ValueError(
            "Expected 0 <= low < high"
        )

    # 1. Preprocess image
    gray, blurred = preprocess_image(
        image,
        kernel_size=kernel_size
    )

    # 2. Apply Canny edge detection
    edges = cv2.Canny(
        blurred,
        threshold1=low_threshold,
        threshold2=high_threshold,
        apertureSize=3,
        L2gradient=True
    )

    # 3. Store intermediate images
    debug = {
        "gray": gray,
        "blurred": blurred
    }

    return edges, debug


def normalize_for_display(image):
    """Normalize numerical data to the range 0-255."""

    normalized = cv2.normalize(
        image,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    return normalized.astype(np.uint8)


if __name__ == "__main__":

    results_dir = (
        Path(__file__).resolve().parent.parent
        / "results"
    )

    image_path = (
        results_dir / "runway_perspective.png"
    )

    # Load only the image, not ground truth
    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(
            f"Could not load {image_path}"
        )

    # Run edge detection
    edges, debug = detect_edges(image)

    # Calculate Sobel gradients for visualization
    gx, gy, magnitude, direction = (
        calculate_gradients(debug["blurred"])
    )

    # Normalize gradient images for display
    gx_display = normalize_for_display(
        np.abs(gx)
    )

    gy_display = normalize_for_display(
        np.abs(gy)
    )

    magnitude_display = normalize_for_display(
        magnitude
    )

    # Save intermediate results
    outputs = {
        "runway_gray": debug["gray"],
        "runway_blurred": debug["blurred"],
        "runway_gradient_x": gx_display,
        "runway_gradient_y": gy_display,
        "runway_gradient_magnitude": magnitude_display,
        "runway_edges": edges
    }

    for name, output in outputs.items():
        cv2.imwrite(
            str(results_dir / f"{name}.png"),
            output
        )

    # Basic statistics
    edge_count = np.count_nonzero(edges)
    edge_density = edge_count / edges.size

    print("Edge detection complete")
    print("Image shape:", edges.shape)
    print("Edge pixels:", edge_count)
    print(f"Edge density: {edge_density:.2%}")

    # Display processing stages
    cv2.imshow("Original", image)
    cv2.imshow("Grayscale", debug["gray"])
    cv2.imshow("Gaussian blur", debug["blurred"])
    cv2.imshow("Sobel X", gx_display)
    cv2.imshow("Sobel Y", gy_display)
    cv2.imshow("Gradient magnitude", magnitude_display)
    cv2.imshow("Canny edges", edges)

    cv2.waitKey(0)
    cv2.destroyAllWindows()
