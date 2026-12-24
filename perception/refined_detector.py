import numpy as np

from perception.runway_detection import (
    detect_runway
)

from perception.line_clustering import (
    cluster_segments,
    segments_to_points
)

from perception.line_fitting import (
    fit_line_ransac
)

from perception.runway_geometry import (
    estimate_alignment,
    x_at_y
)


def refine_boundary(
    seed_line,
    segments,
    image_shape
):
    """Cluster supporting segments and fit a line."""

    height = image_shape[0]

    cluster = cluster_segments(
        seed_line,
        segments,
        distance_threshold=max(
            3, 0.015 * height
        ),
        angle_threshold=5
    )

    points = segments_to_points(
        cluster,
        spacing=max(3, 0.015 * height)
    )

    refined = fit_line_ransac(
        points,
        iterations=100,
        distance_threshold=max(
            2, 0.008 * height
        )
    )

    if refined is None:
        return None, cluster, points

    inlier_points = points[
        refined["inliers"]
    ]

    refined["y_min"] = float(
        np.min(inlier_points[:, 1])
    )

    refined["y_max"] = float(
        np.max(inlier_points[:, 1])
    )

    return refined, cluster, points


def valid_boundary_pair(
    left,
    right,
    image_shape
):
    """Validate refined lines before using them."""

    height, width = image_shape[:2]

    y_near = 0.85 * (height - 1)
    y_far = 0.45 * (height - 1)

    w_near = (
        x_at_y(right, y_near)
        - x_at_y(left, y_near)
    )

    w_far = (
        x_at_y(right, y_far)
        - x_at_y(left, y_far)
    )

    if not np.isfinite([w_near, w_far]).all():
        return False

    if not 0.08 * width <= w_near <= 1.5 * width:
        return False

    if not 0 < w_far < w_near:
        return False

    return True


def detect_runway_refined(image):
    """Detect and refine runway geometry."""

    # Module 4 baseline detector
    baseline, debug = detect_runway(image)

    if baseline is None:
        return None, debug

    segments = debug["filtered_lines"]

    # Refine both initial boundaries
    left, left_cluster, left_points = (
        refine_boundary(
            baseline["left"],
            segments,
            image.shape
        )
    )

    right, right_cluster, right_points = (
        refine_boundary(
            baseline["right"],
            segments,
            image.shape
        )
    )

    debug.update({
        "baseline": baseline,
        "left_cluster": left_cluster,
        "right_cluster": right_cluster,
        "left_points": left_points,
        "right_points": right_points
    })

    # Reject failed fits
    if left is None or right is None:
        return None, debug

    # Basic fitting-quality requirement
    if (
        left["inlier_ratio"] < 0.5
        or right["inlier_ratio"] < 0.5
    ):
        return None, debug

    if not valid_boundary_pair(
        left, right, image.shape
    ):
        return None, debug

    alignment = estimate_alignment(
        left, right, image.shape
    )

    if alignment is None:
        return None, debug

    result = {
        "left": left,
        "right": right,
        "alignment": alignment
    }

    return result, debug
