import cv2
import numpy as np

from perception.runway_segmentation import (
    segment_runway
)


def order_runway_corners(points):
    """
    Order corners as:
        far-left
        far-right
        near-right
        near-left

    Assumes a conventional forward approach
    with moderate camera roll.
    """

    points = np.asarray(
        points,
        dtype=np.float64
    ).reshape(4, 2)

    # Sort according to vertical position.
    sorted_points = points[
        np.argsort(points[:, 1])
    ]

    far_points = sorted_points[:2]
    near_points = sorted_points[2:]

    # Sort each pair from left to right.
    far_points = far_points[
        np.argsort(far_points[:, 0])
    ]

    near_points = near_points[
        np.argsort(near_points[:, 0])
    ]

    return np.array([
        far_points[0],
        far_points[1],
        near_points[1],
        near_points[0]
    ], dtype=np.float64)


def approximate_quadrilateral(contour):
    """
    Approximate a contour using four vertices.
    """

    perimeter = cv2.arcLength(
        contour,
        True
    )

    if perimeter <= 0:
        return None

    # Try several approximation tolerances.
    for fraction in np.linspace(
        0.002, 0.04, 20
    ):

        epsilon = fraction * perimeter

        polygon = cv2.approxPolyDP(
            contour,
            epsilon,
            True
        )

        if len(polygon) != 4:
            continue

        if not cv2.isContourConvex(polygon):
            continue

        return polygon.reshape(4, 2)

    return None


def detect_runway_corners(
    image,
    max_saturation=40,
    min_value=40,
    min_area_fraction=0.001,
    use_surroundings=False
):
    """
    Detect four physical runway corners
    from an image.

    Returns:
        result: Detection dictionary or None.
        debug: Intermediate images.
    """

    if use_surroundings:
        from perception.runway_segmentation import segment_by_surroundings
        mask, debug = segment_by_surroundings(image)
    else:
        mask, debug = segment_runway(
            image, max_saturation=max_saturation, min_value=min_value
        )

    height, width = image.shape[:2]

    image_area = height * width

    contours, _ = cv2.findContours(
        mask.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    candidates = []

    for contour in contours:

        area = cv2.contourArea(contour)

        area_fraction = area / image_area

        if area_fraction < min_area_fraction:
            continue

        # Reject extremely large regions.
        if area_fraction > 0.8:
            continue

        polygon = approximate_quadrilateral(
            contour
        )

        if polygon is None:
            continue

        corners = order_runway_corners(
            polygon
        )

        # Reject potentially clipped runways.
        margin = 2

        if (
            np.any(corners[:, 0] <= margin)
            or np.any(corners[:, 0] >= width - 1 - margin)
            or np.any(corners[:, 1] <= margin)
            or np.any(corners[:, 1] >= height - 1 - margin)
        ):
            continue

        ordered_contour = corners.astype(
            np.float32
        ).reshape(-1, 1, 2)

        if not cv2.isContourConvex(
            ordered_contour
        ):
            continue

        far_width = np.linalg.norm(
            corners[1] - corners[0]
        )

        near_width = np.linalg.norm(
            corners[2] - corners[3]
        )

        # Perspective consistency check.
        if near_width <= far_width:
            continue

        polygon_area = cv2.contourArea(
            ordered_contour
        )

        if polygon_area <= 0:
            continue

        # Measure how well the polygon
        # approximates the segmented region.
        area_agreement = (
            min(area, polygon_area)
            / max(area, polygon_area)
        )

        if area_agreement < 0.85:
            continue

        score = area_fraction * area_agreement

        candidates.append({
            "corners": corners,
            "contour": contour,
            "area_px": float(area),
            "area_fraction": float(area_fraction),
            "far_width_px": float(far_width),
            "near_width_px": float(near_width),
            "area_agreement": float(area_agreement),
            "score": float(score)
        })

    debug["contours"] = contours

    if not candidates:
        return None, debug

    candidates.sort(
        key=lambda candidate: candidate["score"],
        reverse=True
    )

    result = candidates[0]

    result["candidate_count"] = len(candidates)

    return result, debug


def draw_detected_corners(image, result):

    overlay = image.copy()

    if result is None:

        cv2.putText(
            overlay,
            "Runway corners not detected",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2
        )

        return overlay

    corners = np.rint(
        result["corners"]
    ).astype(np.int32)

    cv2.polylines(
        overlay,
        [corners],
        True,
        (0, 255, 255),
        2
    )

    labels = [
        "FL", "FR", "NR", "NL"
    ]

    for point, label in zip(corners, labels):

        x, y = point

        cv2.circle(
            overlay,
            (x, y),
            5,
            (0, 0, 255),
            -1
        )

        cv2.putText(
            overlay,
            label,
            (x + 8, y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1
        )

    return overlay
