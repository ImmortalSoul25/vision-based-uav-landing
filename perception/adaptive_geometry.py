import numpy as np


def adaptive_reference_y(
    left_points,
    right_points,
    fraction=0.85,
    min_span=20.0
):
    if not 0 <= fraction <= 1:
        raise ValueError("Fraction must be between 0 and 1")

    left_points = np.asarray(
        left_points, dtype=float
    ).reshape(-1, 2)

    right_points = np.asarray(
        right_points, dtype=float
    ).reshape(-1, 2)

    if len(left_points) < 2 or len(right_points) < 2:
        return None

    if not (
        np.isfinite(left_points).all()
        and np.isfinite(right_points).all()
    ):
        return None

    y_min = max(
        np.min(left_points[:, 1]),
        np.min(right_points[:, 1])
    )

    y_max = min(
        np.max(left_points[:, 1]),
        np.max(right_points[:, 1])
    )

    span = y_max - y_min

    if span < min_span:
        return None

    reference_y = y_min + fraction * span

    return float(reference_y)


def estimate_adaptive_geometry(
    left,
    right,
    left_points,
    right_points,
    image_shape,
    fraction=0.85
):
    height, width = image_shape[:2]

    reference_y = adaptive_reference_y(
        left_points,
        right_points,
        fraction=fraction
    )

    if reference_y is None:
        return None

    if not 0 <= reference_y < height:
        return None

    cx = (width - 1) / 2
    cy = (height - 1) / 2

    a_left = left["a"]
    b_left = left["b"]

    a_right = right["a"]
    b_right = right["b"]

    if not np.isfinite([
        a_left, b_left, a_right, b_right
    ]).all():
        return None

    left_x = a_left * reference_y + b_left
    right_x = a_right * reference_y + b_right

    runway_width = right_x - left_x

    if runway_width < 10:
        return None

    if not 0 <= left_x < right_x < width:
        return None

    center_x = (left_x + right_x) / 2

    center_a = (a_left + a_right) / 2
    center_b = (b_left + b_right) / 2

    lateral_error = center_x - cx

    normalized_error = lateral_error / (width / 2)

    runway_relative_error = (
        lateral_error / (runway_width / 2)
    )

    angular_error = np.degrees(
        np.arctan(-center_a)
    )

    denominator = a_left - a_right

    if abs(denominator) < 1e-6:
        vanishing_point = None

    else:
        vp_y = (b_right - b_left) / denominator
        vp_x = a_left * vp_y + b_left

        vanishing_point = np.array([
            vp_x, vp_y
        ])

        # The boundaries should converge above
        # the selected reference row.
        if vp_y >= reference_y:
            return None

    return {
        "image_center": (cx, cy),

        "reference_y": reference_y,

        "left_x": float(left_x),
        "right_x": float(right_x),
        "center_x": float(center_x),

        "runway_width_px": float(runway_width),

        "centerline": {
            "a": float(center_a),
            "b": float(center_b)
        },

        "vanishing_point": vanishing_point,

        "lateral_error_px": float(lateral_error),

        "normalized_error": float(normalized_error),

        "runway_relative_error": float(
            runway_relative_error
        ),

        "angular_error_deg": float(angular_error)
    }