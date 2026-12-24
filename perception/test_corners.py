import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from camera.intrinsics import (
    create_intrinsic_matrix
)

from perception.corner_detection import (
    detect_runway_corners,
    draw_detected_corners
)

from perception.pose_estimation import (
    estimate_pose,
    CORNER_ORDER
)


def test_image(
    image_path,
    max_saturation=40,
    show=True,
    evaluate=False
):

    print(f"\nLoading: {image_path}")

    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(image_path)

    result, debug = detect_runway_corners(
        image,
        max_saturation=max_saturation
    )

    overlay = draw_detected_corners(
        image,
        result
    )

    root = Path(__file__).resolve().parent.parent

    output_dir = (
        root / "results" / "corners"
        / image_path.stem
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    cv2.imwrite(
        str(output_dir / "mask.png"),
        debug["mask"]
    )

    cv2.imwrite(
        str(output_dir / "saturation.png"),
        debug["saturation"]
    )

    cv2.imwrite(
        str(output_dir / "corners.png"),
        overlay
    )

    if result is None:

        print("Runway corner detection failed")

    else:

        corners = result["corners"]

        print("\nDETECTED CORNERS")

        for name, point in zip(
            CORNER_ORDER, corners
        ):

            print(
                f"{name}: "
                f"({point[0]:.2f}, {point[1]:.2f})"
            )

        print(
            "\nCandidate count:",
            result["candidate_count"]
        )

        print(
            "Area agreement:",
            result["area_agreement"]
        )

        # Only use the known synthetic camera
        # and runway dimensions for physical tests.
        if evaluate:

            K = create_intrinsic_matrix()

            pose = estimate_pose(
                corners,
                K,
                runway_length=150.0,
                runway_width=15.0
            )

            if pose is None:

                print("\nPose estimation failed")

            else:

                print("\nESTIMATED PHYSICAL POSE")

                keys = [
                    "distance_to_threshold_m",
                    "cross_track_error_m",
                    "altitude_m",
                    "roll_deg",
                    "pitch_deg",
                    "yaw_deg",
                    "reprojection_rmse_px"
                ]

                for key in keys:
                    print(f"{key}: {pose[key]:.4f}")

            # Ground truth is loaded only after
            # detection and pose estimation.
            gt_path = image_path.with_name(
                image_path.stem + "_gt.json"
            )

            if gt_path.exists():

                with open(gt_path, "r") as file:
                    gt = json.load(file)

                true_corners = np.array([
                    gt["corners"][name]
                    for name in CORNER_ORDER
                ], dtype=np.float64)

                errors = np.linalg.norm(
                    corners - true_corners,
                    axis=1
                )

                print("\nCORNER DETECTION ERRORS")

                for name, error in zip(
                    CORNER_ORDER, errors
                ):

                    print(
                        f"{name}: {error:.4f} px"
                    )

                print(
                    "Corner RMSE:",
                    np.sqrt(np.mean(errors ** 2)),
                    "px"
                )

                if pose is not None:

                    actual = gt["aircraft_state"]

                    actual_position = np.asarray(
                        actual["position"],
                        dtype=float
                    )

                    position_error = (
                        pose["position"]
                        - actual_position
                    )

                    print("\nPHYSICAL POSE ERRORS")

                    print(
                        "Along-track error:",
                        -position_error[0], "m"
                    )

                    print(
                        "Cross-track error:",
                        position_error[1], "m"
                    )

                    print(
                        "Altitude error:",
                        -position_error[2], "m"
                    )

                    print(
                        "Position error:",
                        np.linalg.norm(position_error),
                        "m"
                    )

                    for key in [
                        "roll_deg",
                        "pitch_deg",
                        "yaw_deg"
                    ]:

                        error = (
                            pose[key] - actual[key] + 180
                        ) % 360 - 180

                        print(f"{key} error: {error:.4f}")

    print(f"\nSaved outputs: {output_dir}")

    if show:

        outputs = {
            "Original": image,
            "Saturation": debug["saturation"],
            "Runway mask": debug["mask"],
            "Detected corners": overlay
        }

        for name, output in outputs.items():

            cv2.namedWindow(
                name,
                cv2.WINDOW_NORMAL
            )

            cv2.imshow(name, output)

            cv2.resizeWindow(name, 960, 540)

        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        type=str,
        default="results/physical/centered.png"
    )

    parser.add_argument(
        "--saturation",
        type=int,
        default=40
    )

    parser.add_argument(
        "--no-show",
        action="store_true"
    )

    parser.add_argument(
        "--evaluate",
        action="store_true"
    )

    args = parser.parse_args()

    test_image(
        Path(args.image),
        max_saturation=args.saturation,
        show=not args.no_show,
        evaluate=args.evaluate
    )