import numpy as np


def adaptive_reference_row(
    left_points,
    right_points,
    image_height,
    fraction=0.85
):
    """
    Select a reference row inside the common
    visible support of both runway boundaries.

    Points must have shape (N, 2), in (x, y) order.
    """

    if not 0 <= fraction <= 1:
        raise ValueError("Fraction must be between 0 and 1")

    left = np.asarray(
        left_points, dtype=float
    ).reshape(-1, 2)

    right = np.asarray(
        right_points, dtype=float
    ).reshape(-1, 2)

    if len(left) < 2 or len(right) < 2:
        return None

    if not (
        np.isfinite(left).all()
        and np.isfinite(right).all()
    ):
        return None

    y_min = max(
        np.min(left[:, 1]),
        np.min(right[:, 1]),
        0
    )

    y_max = min(
        np.max(left[:, 1]),
        np.max(right[:, 1]),
        image_height - 1
    )

    if y_max <= y_min:
        return None

    reference_y = (
        y_min + fraction * (y_max - y_min)
    )

    return float(reference_y)