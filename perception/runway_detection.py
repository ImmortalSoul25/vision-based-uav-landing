import cv2
import numpy as np

from itertools import combinations

from perception.edge_detection import detect_edges

from perception.line_detection import (
    detect_line_segments,
    line_properties
)

from perception.line_filtering import (
    apply_roi,
    filter_segments
)


def segment_to_line(segment):
    """Convert endpoints into x = a*y + b."""

    x1, y1, x2, y2 = map(float, segment)

    dy = y2 - y1

    if abs(dy) < 1e-8:
        return None

    a = (x2 - x1) / dy
    b = x1 - a * y1

    return {
        "a": a,
        "b": b,
        "segment": segment,
        "length": line_properties(segment)["length"]
    }


def x_at_y(line, y):
    """Evaluate horizontal position at image row y."""

    return line["a"] * y + line["b"]


def select_runway_pair(lines, image_shape):
    """Find a plausible pair of runway boundaries."""

    height, width = image_shape[:2]

    y_near = 0.85 * (height - 1)
    y_far = 0.45 * (height - 1)

    candidates = []

    for segment in lines:

        line = segment_to_line(segment)

        if line is not None:
            candidates.append(line)

    # Limit pair search to the longest candidates
    candidates.sort(
        key=lambda line: line["length"],
        reverse=True
    )

    candidates = candidates[:50]

    best_pair = None
    best_score = -np.inf

    for line1, line2 in combinations(candidates, 2):

        # Assign left/right using the near reference row
        if x_at_y(line1, y_near) < x_at_y(line2, y_near):
            left, right = line1, line2
        else:
            left, right = line2, line1

        # Apparent widths at reference rows
        w_near = (
            x_at_y(right, y_near)
            - x_at_y(left, y_near)
        )

        w_far = (
            x_at_y(right, y_far)
            - x_at_y(left, y_far)
        )

        # Reject narrow or excessively wide pairs
        if not 0.08 * width <= w_near <= 1.5 * width:
            continue

        # Boundaries must not cross between reference rows
        if w_far <= 0:
            continue

        # Runway should become wider towards the camera
        if w_near <= w_far:
            continue

        # Reject lines with implausible near-row positions
        x_left = x_at_y(left, y_near)
        x_right = x_at_y(right, y_near)

        if x_left < -0.5 * width:
            continue

        if x_right > 1.5 * width:
            continue

        # Prefer long, well-separated segments
        score = (
            (left["length"] + right["length"]) / height
            + 0.5 * w_near / width
        )

        if score > best_score:

            best_score = score

            best_pair = {
                "left": left,
                "right": right,
                "score": float(score),
                "near_width": float(w_near),
                "far_width": float(w_far),
                "y_near": y_near,
                "y_far": y_far
            }

    return best_pair


def detect_runway(image):
    """Detect candidate runway boundaries from an image."""

    # Stage 1: Canny edge detection
    edges, debug = detect_edges(image)

    # Stage 2: Region of interest
    roi_edges = apply_roi(edges)

    # Stage 3: Hough line detection
    height = image.shape[0]

    raw_lines = detect_line_segments(
        roi_edges,
        threshold=40,
        min_line_length=max(10, int(0.05 * height)),
        max_line_gap=max(5, int(0.03 * height))
    )

    # Stage 4: Geometric filtering
    filtered_lines = filter_segments(
        raw_lines,
        image.shape
    )

    # Stage 5: Select candidate runway boundaries
    runway = select_runway_pair(
        filtered_lines,
        image.shape
    )

    debug.update({
        "edges": edges,
        "roi_edges": roi_edges,
        "raw_lines": raw_lines,
        "filtered_lines": filtered_lines
    })

    return runway, debug


def draw_runway(image, runway):
    """Visualize the selected boundary candidates."""

    overlay = image.copy()

    if runway is None:

        cv2.putText(
            overlay,
            "Runway not detected",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

        return overlay

    for key, color in [
        ("left", (255, 150, 0)),
        ("right", (0, 255, 255))
    ]:

        line = runway[key]

        # Draw only the observed segment
        x1, y1, x2, y2 = np.rint(
            line["segment"]
        ).astype(int)

        cv2.line(
            overlay,
            (x1, y1),
            (x2, y2),
            color,
            3
        )

    # Draw estimated width at near reference row
    y = runway["y_near"]

    xl = int(round(x_at_y(runway["left"], y)))
    xr = int(round(x_at_y(runway["right"], y)))

    cv2.line(
        overlay,
        (xl, int(y)),
        (xr, int(y)),
        (0, 255, 0),
        2
    )

    cv2.putText(
        overlay,
        f"Pair score: {runway['score']:.2f}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    return overlay
