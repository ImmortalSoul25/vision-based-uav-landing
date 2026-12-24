import cv2
import numpy as np

from perception.edge_detection import detect_edges


def detect_line_segments(
    edges,
    rho=1,
    theta=np.pi / 180,
    threshold=40,
    min_line_length=40,
    max_line_gap=20
):
    """Extract line segments from a binary edge map."""

    lines = cv2.HoughLinesP(
        edges,
        rho=rho,
        theta=theta,
        threshold=threshold,
        minLineLength=min_line_length,
        maxLineGap=max_line_gap
    )

    # HoughLinesP returns None if no lines are found
    if lines is None:
        return np.empty((0, 4), dtype=np.int32)

    return lines.reshape(-1, 4)


def line_properties(line):
    """Calculate geometric properties of a segment."""

    x1, y1, x2, y2 = map(float, line)

    dx = x2 - x1
    dy = y2 - y1

    length = np.hypot(dx, dy)

    # Orientation between -90 and +90 degrees
    angle = np.degrees(np.arctan2(dy, dx))
    angle = (angle + 90) % 180 - 90

    midpoint = (
        (x1 + x2) / 2,
        (y1 + y2) / 2
    )

    return {
        "length": float(length),
        "angle": float(angle),
        "midpoint": midpoint
    }


def draw_segments(
    image,
    lines,
    color=(0, 255, 0),
    thickness=2
):
    """Draw detected segments without modifying input."""

    overlay = image.copy()

    for line in lines:

        x1, y1, x2, y2 = np.rint(
            line
        ).astype(int)

        cv2.line(
            overlay,
            (x1, y1),
            (x2, y2),
            color,
            thickness
        )

    return overlay


def extract_lines(image):
    """Run Canny followed by probabilistic Hough."""

    edges, debug = detect_edges(image)

    lines = detect_line_segments(edges)

    debug["edges"] = edges

    return lines, debug
