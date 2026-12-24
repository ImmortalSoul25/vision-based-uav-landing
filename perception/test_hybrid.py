import argparse
import time

from pathlib import Path

import cv2
import numpy as np

from perception.hybrid_perception import (
    HybridPerception,
    PerceptionConfig,
    PerceptionMode
)

from perception.corner_detection import (
    draw_detected_corners
)


def draw_result(image, result, debug):

    output = image.copy()

    colors = {
        PerceptionMode.FULL_POSE: (0, 255, 0),
        PerceptionMode.GEOMETRY_ONLY: (0, 200, 255),
        PerceptionMode.LOST: (0, 0, 255)
    }

    color = colors[result.mode]

    if result.has_pose:

        output = draw_detected_corners(
            output,
            debug["corner_result"]
        )

    if result.has_geometry:

        g = result.geometry

        y = int(round(g["reference_y"]))

        left_x = int(round(g["left_x"]))
        right_x = int(round(g["right_x"]))
        center_x = int(round(g["center_x"]))

        cx = int(round(g["image_center"][0]))

        cv2.line(
            output,
            (left_x, y),
            (right_x, y),
            (0, 255, 0),
            2
        )

        cv2.line(
            output,
            (cx, 0),
            (cx, output.shape[0] - 1),
            (255, 255, 0),
            1
        )

        cv2.line(
            output,
            (cx, y),
            (center_x, y),
            (0, 0, 255),
            2
        )

        cv2.circle(
            output,
            (center_x, y),
            4,
            (255, 255, 255),
            -1
        )

        vp = g["vanishing_point"]

        if vp is not None:

            vx, vy = np.rint(vp).astype(int)

            h, w = output.shape[:2]

            if 0 <= vx < w and 0 <= vy < h:

                cv2.circle(
                    output,
                    (vx, vy),
                    5,
                    (0, 0, 255),
                    -1
                )

    lines = [f"Mode: {result.mode.value}"]

    if result.has_pose:

        p = result.pose

        lines.extend([
            f"Distance: {p['distance_to_threshold_m']:.2f} m",
            f"Cross-track: {p['cross_track_error_m']:+.2f} m",
            f"Altitude: {p['altitude_m']:.2f} m",
            f"Roll: {p['roll_deg']:+.2f} deg",
            f"Pitch: {p['pitch_deg']:+.2f} deg",
            f"Yaw: {p['yaw_deg']:+.2f} deg"
        ])

    elif result.has_geometry:

        g = result.geometry

        lines.extend([
            f"Lateral: {g['lateral_error_px']:+.1f} px",
            f"Angle: {g['angular_error_deg']:+.2f} deg",
            f"Width: {g['runway_width_px']:.1f} px"
        ])

    scale = max(
        0.4,
        min(0.7, image.shape[1] / 1000)
    )

    for i, line in enumerate(lines):

        position = (10, 25 + i * 24)

        cv2.putText(
            output,
            line,
            position,
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (0, 0, 0),
            3,
            cv2.LINE_AA
        )

        cv2.putText(
            output,
            line,
            position,
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            1,
            cv2.LINE_AA
        )

    return output


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        default="results/physical/centered.png"
    )

    parser.add_argument(
        "--geometry-only",
        action="store_true"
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

    args = parser.parse_args()

    image_path = Path(args.image)

    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(image_path)

    print(f"Loading: {image_path}")

    K = None

    if not args.geometry_only:

        # Use the same import as test_corners.py
        from camera.intrinsics import (
            create_intrinsic_matrix
        )

        K = create_intrinsic_matrix()

    config = PerceptionConfig(
        max_saturation=args.saturation
    )

    perception = HybridPerception(
        camera_matrix=K,
        config=config
    )

    start = time.perf_counter()

    result, debug = perception.process(image)

    elapsed_ms = (
        time.perf_counter() - start
    ) * 1000

    print("\nPERCEPTION RESULT")
    print("-" * 50)

    print("Mode:", result.mode.value)
    print("Reason:", result.reason)
    print("Pose status:", debug["pose_status"])
    print("Geometry status:", debug["geometry_status"])

    print(f"Processing time: {elapsed_ms:.2f} ms")

    if result.has_pose:

        print("\nPHYSICAL POSE")

        for key in [
            "distance_to_threshold_m",
            "cross_track_error_m",
            "altitude_m",
            "roll_deg",
            "pitch_deg",
            "yaw_deg",
            "reprojection_rmse_px"
        ]:

            print(f"{key}: {result.pose[key]:.4f}")

    if result.has_geometry:

        print("\nADAPTIVE IMAGE GEOMETRY")

        for key, value in result.geometry.items():

            if isinstance(value, (int, float)):

                print(f"{key}: {value:.4f}")

            else:

                print(f"{key}: {value}")

    output = draw_result(
        image,
        result,
        debug
    )

    output_dir = (
        Path("results")
        / "hybrid"
        / image_path.stem
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = output_dir / "hybrid.png"

    cv2.imwrite(str(output_path), output)

    print(f"\nSaved: {output_path}")

    if not args.no_show:

        cv2.namedWindow(
            "Hybrid Perception",
            cv2.WINDOW_NORMAL
        )

        cv2.imshow(
            "Hybrid Perception",
            output
        )

        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()