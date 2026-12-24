import numpy as np

from perception.line_detection import line_properties


def apply_roi(edges, top_fraction=0.2):
    """Keep the lower portion of an edge map."""

    if not 0 <= top_fraction < 1:
        raise ValueError("Invalid ROI fraction")

    height, width = edges.shape

    cutoff = int(height * top_fraction)

    masked = edges.copy()

    masked[:cutoff, :] = 0

    return masked


def filter_segments(
    lines,
    image_shape,
    min_angle=20,
    min_length_fraction=0.08
):
    """Reject short and nearly horizontal segments."""

    height, width = image_shape[:2]

    min_length = min_length_fraction * height

    accepted = []

    for line in lines:

        properties = line_properties(line)

        if properties["length"] < min_length:
            continue

        if abs(properties["angle"]) < min_angle:
            continue

        accepted.append(line)

    return np.asarray(
        accepted, dtype=np.int32
    ).reshape(-1, 4)
