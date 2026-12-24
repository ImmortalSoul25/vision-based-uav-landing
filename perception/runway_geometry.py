import numpy as np


def x_at_y(line, y):
    """Evaluate x = a*y + b."""

    return line["a"] * y + line["b"]


def line_intersection(
    line1,
    line2,
    epsilon=1e-6
):
    """Calculate intersection of two image lines."""

    a1 = line1["a"]
    b1 = line1["b"]

    a2 = line2["a"]
    b2 = line2["b"]

    denominator = a1 - a2

    if abs(denominator) < epsilon:
        return None

    y = (b2 - b1) / denominator
    x = a1 * y + b1

    if not np.isfinite([x, y]).all():
        return None

    return np.array([x, y], dtype=float)


def estimate_centerline(left, right):
    """Estimate the row-midpoint centreline."""

    return {
        "a": (left["a"] + right["a"]) / 2,
        "b": (left["b"] + right["b"]) / 2
    }


def estimate_alignment(
    left,
    right,
    image_shape,
    reference_fraction=0.85
):
    """Calculate image-space runway measurements."""

    height, width = image_shape[:2]

    if not 0 <= reference_fraction <= 1:
        raise ValueError("Invalid reference row")

    cx = (width - 1) / 2
    cy = (height - 1) / 2

    y_ref = reference_fraction * (height - 1)

    x_left = x_at_y(left, y_ref)
    x_right = x_at_y(right, y_ref)

    runway_width = x_right - x_left

    if runway_width <= 1e-6:
        return None

    centerline = estimate_centerline(
        left, right
    )

    x_center = x_at_y(
        centerline, y_ref
    )

    lateral_error = x_center - cx

    normalized_error = (
        lateral_error / (width / 2)
    )

    runway_relative_error = (
        lateral_error / (runway_width / 2)
    )

    angular_error = np.degrees(
        np.arctan2(-centerline["a"], 1)
    )

    vanishing_point = line_intersection(
        left, right
    )

    return {
        "image_center": (cx, cy),
        "reference_y": float(y_ref),
        "left_x": float(x_left),
        "right_x": float(x_right),
        "center_x": float(x_center),
        "runway_width_px": float(runway_width),
        "centerline": centerline,
        "vanishing_point": vanishing_point,
        "lateral_error_px": float(lateral_error),
        "normalized_error": float(normalized_error),
        "runway_relative_error": float(
            runway_relative_error
        ),
        "angular_error_deg": float(angular_error)
    }
