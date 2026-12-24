import cv2
import numpy as np

from perception.line_clustering import (
    point_line_distance
)


def fit_line_tls(points):
    """Fit x = a*y + b using total least squares."""

    points = np.asarray(
        points, dtype=np.float32
    ).reshape(-1, 2)

    if len(points) < 2:
        return None

    if np.ptp(points[:, 1]) < 1e-6:
        return None

    vx, vy, x0, y0 = cv2.fitLine(
        points,
        cv2.DIST_L2,
        0,
        0.01,
        0.01
    ).flatten()

    if abs(vy) < 1e-6:
        return None

    a = float(vx / vy)
    b = float(x0 - a * y0)

    return {
        "a": a,
        "b": b
    }


def fit_line_ransac(
    points,
    iterations=100,
    distance_threshold=4,
    seed=42
):
    """Robustly fit a line using RANSAC."""

    points = np.asarray(
        points, dtype=float
    ).reshape(-1, 2)

    if len(points) < 2:
        return None

    rng = np.random.default_rng(seed)

    best_inliers = None
    best_count = 0
    best_error = np.inf

    for _ in range(iterations):

        indices = rng.choice(
            len(points),
            size=2,
            replace=False
        )

        p1, p2 = points[indices]

        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]

        # Reject nearly horizontal hypotheses
        if abs(dy) < 1e-6:
            continue

        a = dx / dy
        b = p1[0] - a * p1[1]

        candidate = {
            "a": a,
            "b": b
        }

        distances = point_line_distance(
            points, candidate
        )

        inliers = (
            distances <= distance_threshold
        )

        count = int(np.count_nonzero(inliers))

        if count < 2:
            continue

        error = float(
            np.mean(distances[inliers])
        )

        # Prefer more inliers, then lower error
        if (
            count > best_count
            or (
                count == best_count
                and error < best_error
            )
        ):

            best_count = count
            best_error = error
            best_inliers = inliers

    if best_inliers is None:
        return None

    # Refit using all best-model inliers
    line = fit_line_tls(
        points[best_inliers]
    )

    if line is None:
        return None

    # Recalculate residuals after refitting
    distances = point_line_distance(
        points, line
    )

    inliers = (
        distances <= distance_threshold
    )

    if np.count_nonzero(inliers) < 2:
        return None

    line["inlier_count"] = int(
        np.count_nonzero(inliers)
    )

    line["point_count"] = len(points)

    line["inlier_ratio"] = float(
        np.mean(inliers)
    )

    line["rmse"] = float(
        np.sqrt(
            np.mean(distances[inliers] ** 2)
        )
    )

    line["inliers"] = inliers

    return line
