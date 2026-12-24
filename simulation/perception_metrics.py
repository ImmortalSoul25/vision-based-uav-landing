import numpy as np


def calculate_error_metrics(actual, estimated):

    actual = np.asarray(
        actual, dtype=float
    )

    estimated = np.asarray(
        estimated, dtype=float
    )

    valid = (
        np.isfinite(actual)
        & np.isfinite(estimated)
    )

    if not np.any(valid):
        return None

    error = estimated[valid] - actual[valid]

    return {
        "count": int(np.sum(valid)),

        "mae": float(
            np.mean(np.abs(error))
        ),

        "rmse": float(
            np.sqrt(np.mean(error ** 2))
        ),

        "bias": float(
            np.mean(error)
        ),

        "max_error": float(
            np.max(np.abs(error))
        ),

        "std": float(
            np.std(error)
        )
    }


def calculate_angular_error(actual, estimated):

    actual = np.asarray(
        actual, dtype=float
    )

    estimated = np.asarray(
        estimated, dtype=float
    )

    error = (
        (estimated - actual + 180)
        % 360
    ) - 180

    return error


def calculate_availability(records):

    total = len(records)

    if total == 0:
        raise ValueError("No records available")

    counts = {
        "FULL_POSE": 0,
        "GEOMETRY_ONLY": 0,
        "LOST": 0
    }

    for record in records:

        counts[record["mode"]] += 1

    return {
        "total": total,

        **counts,

        "pose_availability": (
            counts["FULL_POSE"] / total
        ),

        "detection_availability": (
            (
                counts["FULL_POSE"]
                + counts["GEOMETRY_ONLY"]
            ) / total
        )
    }