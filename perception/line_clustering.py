import numpy as np

from perception.line_detection import line_properties


def angular_difference(angle1, angle2):
    """Smallest difference between line orientations."""

    return abs(
        (angle1 - angle2 + 90) % 180 - 90
    )


def point_line_distance(points, line):
    """Perpendicular distances to x = a*y + b."""

    points = np.asarray(points, dtype=float)

    xs = points[..., 0]
    ys = points[..., 1]

    a = line["a"]
    b = line["b"]

    return (
        np.abs(xs - a * ys - b)
        / np.hypot(1, a)
    )


def cluster_segments(
    seed_line,
    segments,
    distance_threshold=8,
    angle_threshold=5
):
    """Collect segments similar to a seed boundary."""

    seed_segment = seed_line["segment"]

    seed_angle = line_properties(
        seed_segment
    )["angle"]

    cluster = []

    for segment in segments:

        angle = line_properties(
            segment
        )["angle"]

        angle_error = angular_difference(
            angle, seed_angle
        )

        if angle_error > angle_threshold:
            continue

        endpoints = np.asarray(
            segment, dtype=float
        ).reshape(2, 2)

        distances = point_line_distance(
            endpoints, seed_line
        )

        # Both endpoints must be close
        if np.max(distances) > distance_threshold:
            continue

        cluster.append(segment)

    # Always retain the original seed if necessary
    if not cluster:
        cluster.append(seed_segment)

    return np.asarray(
        cluster, dtype=float
    ).reshape(-1, 4)


def segments_to_points(segments, spacing=10):
    """Sample supporting points along Hough segments."""

    points = []

    for segment in segments:

        p1 = np.asarray(
            segment[:2], dtype=float
        )

        p2 = np.asarray(
            segment[2:], dtype=float
        )

        length = np.linalg.norm(p2 - p1)

        n = max(
            2,
            int(np.ceil(length / spacing)) + 1
        )

        t = np.linspace(0, 1, n)

        sampled = (
            p1[None, :]
            + t[:, None] * (p2 - p1)[None, :]
        )

        points.append(sampled)

    if not points:
        return np.empty((0, 2))

    return np.vstack(points)
