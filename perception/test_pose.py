import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from camera.intrinsics import create_intrinsic_matrix

from perception.pose_estimation import (
    estimate_pose,
    CORNER_ORDER
)


def angle_error(estimated, actual):

    return (
        estimated - actual + 180
    ) % 360 - 180


def test_scenario(
    json_path,
    noise_sigma=0.0,
    seed=42
):

    with open(json_path, "r") as file:
        gt = json.load(file)

    image_points = np.array([
        gt["corners"][name]
        for name in CORNER_ORDER
    ], dtype=np.float64)

    # Optionally simulate corner detection errors.
    if noise_sigma > 0:

        rng = np.random.default_rng(seed)

        image_points += rng.normal(
            0,
            noise_sigma,
            image_points.shape
        )

    K = create_intrinsic_matrix()

    result = estimate_pose(
        image_points,
        K,
        runway_length=150.0,
        runway_width=15.0
    )

    print("\n" + "=" * 60)
    print(json_path.stem)
    print("=" * 60)

    if result is None:
        print("Pose estimation failed")
        return None

    actual = gt["aircraft_state"]

    actual_position = np.asarray(
        actual["position"],
        dtype=float
    )

    estimated_position = result["position"]

    position_error = (
        estimated_position - actual_position
    )

    print(
        f"{'Parameter':<20}"
        f"{'Actual':>12}"
        f"{'Estimated':>12}"
        f"{'Error':>12}"
    )

    print("-" * 56)

    values = [
        (
            "Distance (m)",
            -actual_position[0],
            result["distance_to_threshold_m"]
        ),
        (
            "Cross-track (m)",
            actual_position[1],
            result["cross_track_error_m"]
        ),
        (
            "Altitude (m)",
            -actual_position[2],
            result["altitude_m"]
        ),
        (
            "Roll (deg)",
            actual["roll_deg"],
            result["roll_deg"]
        ),
        (
            "Pitch (deg)",
            actual["pitch_deg"],
            result["pitch_deg"]
        ),
        (
            "Yaw (deg)",
            actual["yaw_deg"],
            result["yaw_deg"]
        )
    ]

    for name, truth, estimate in values:

        if "(deg)" in name:
            error = angle_error(estimate, truth)
        else:
            error = estimate - truth

        print(
            f"{name:<20}"
            f"{truth:>12.4f}"
            f"{estimate:>12.4f}"
            f"{error:>12.4f}"
        )

    print(
        "\nPosition error:",
        np.linalg.norm(position_error),
        "m"
    )

    print(
        "Reprojection RMSE:",
        result["reprojection_rmse_px"],
        "px"
    )

    print(
        "Valid pose candidates:",
        result["valid_candidate_count"]
    )

    print(
        "Candidate errors:",
        result["candidate_errors_px"]
    )

    return result


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--scenario",
        type=str,
        default=None
    )

    parser.add_argument(
        "--noise",
        type=float,
        default=0.0
    )

    args = parser.parse_args()

    if args.noise < 0:
        parser.error("Noise must be non-negative")

    root = Path(__file__).resolve().parent.parent

    physical_dir = (
        root / "results" / "physical"
    )

    if args.scenario:

        paths = [
            physical_dir /
            f"{args.scenario}_gt.json"
        ]

    else:

        paths = sorted(
            physical_dir.glob("*_gt.json")
        )

    if not paths:
        raise FileNotFoundError(
            "No physical ground truth files found"
        )

    for path in paths:

        test_scenario(
            path,
            noise_sigma=args.noise
        )