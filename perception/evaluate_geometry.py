import cv2
import numpy as np
import json
import time
import csv

from pathlib import Path

from perception.runway_detection import (
    detect_runway,
    segment_to_line
)

from perception.refined_detector import (
    detect_runway_refined
)

from perception.runway_geometry import (
    x_at_y,
    line_intersection
)


def ground_truth_line(endpoints):

    segment = np.asarray(
        endpoints, dtype=float
    ).reshape(4)

    return segment_to_line(segment)


def boundary_error(
    predicted,
    gt_endpoints,
    image_shape
):
    """Horizontal MAE on visible GT rows."""

    height, width = image_shape[:2]

    gt = ground_truth_line(gt_endpoints)

    if gt is None:
        return np.nan

    endpoints = np.asarray(
        gt_endpoints, dtype=float
    )

    y_min = max(
        0, np.min(endpoints[:, 1])
    )

    y_max = min(
        height - 1,
        np.max(endpoints[:, 1])
    )

    if y_max <= y_min:
        return np.nan

    ys = np.linspace(y_min, y_max, 100)

    gt_xs = x_at_y(gt, ys)

    # Only evaluate visible ground-truth points
    visible = (
        (gt_xs >= 0)
        & (gt_xs < width)
    )

    if not np.any(visible):
        return np.nan

    ys = ys[visible]

    errors = (
        x_at_y(predicted, ys)
        - x_at_y(gt, ys)
    )

    return float(
        np.mean(np.abs(errors))
    )


def calculate_metrics(result, gt, image_shape):

    if result is None:

        return {
            "left_mae": np.nan,
            "right_mae": np.nan,
            "center_error": np.nan,
            "vp_error": np.nan
        }

    left = result["left"]
    right = result["right"]

    gt_left = ground_truth_line(
        gt["left_edge"]
    )

    gt_right = ground_truth_line(
        gt["right_edge"]
    )

    gt_center = ground_truth_line(
        gt["centreline"]
    )

    left_mae = boundary_error(
        left,
        gt["left_edge"],
        image_shape
    )

    right_mae = boundary_error(
        right,
        gt["right_edge"],
        image_shape
    )

    height = image_shape[0]

    y_ref = 0.85 * (height - 1)

    predicted_center = (
        x_at_y(left, y_ref)
        + x_at_y(right, y_ref)
    ) / 2

    center_error = np.nan

    if gt_center is not None:

        center_error = abs(
            predicted_center
            - x_at_y(gt_center, y_ref)
        )

    gt_vp = line_intersection(
        gt_left, gt_right
    )

    predicted_vp = line_intersection(
        left, right
    )

    vp_error = np.nan

    if gt_vp is not None and predicted_vp is not None:

        vp_error = float(
            np.linalg.norm(
                predicted_vp - gt_vp
            )
        )

    return {
        "left_mae": left_mae,
        "right_mae": right_mae,
        "center_error": center_error,
        "vp_error": vp_error
    }


def main():

    root = Path(__file__).resolve().parent.parent

    scenario_dir = root / "results" / "scenarios"

    image_paths = sorted(
        scenario_dir.glob("*.png")
    )

    if not image_paths:
        raise FileNotFoundError(
            "Generate synthetic scenarios first"
        )

    records = []

    for image_path in image_paths:

        image = cv2.imread(str(image_path))

        if image is None:
            print("Skipping:", image_path)
            continue

        gt_path = scenario_dir / (
            image_path.stem + "_gt.json"
        )

        with open(gt_path) as file:
            gt = json.load(file)

        for name, detector in [
            ("baseline", detect_runway),
            ("refined", detect_runway_refined)
        ]:

            start = time.perf_counter()

            result, _ = detector(image)

            elapsed = (
                time.perf_counter() - start
            ) * 1000

            metrics = calculate_metrics(
                result, gt, image.shape
            )

            record = {
                "scenario": image_path.stem,
                "detector": name,
                "pair_found": result is not None,
                **metrics,
                "time_ms": elapsed
            }

            records.append(record)

            print(
                f"{image_path.stem:20s} "
                f"{name:10s} "
                f"Found={str(result is not None):5s} "
                f"L={metrics['left_mae']:7.2f} "
                f"R={metrics['right_mae']:7.2f} "
                f"C={metrics['center_error']:7.2f} "
                f"VP={metrics['vp_error']:7.2f}"
            )

    if not records:
        raise RuntimeError("No results generated")

    output_path = (
        root / "results" / "geometry_evaluation.csv"
    )

    with open(
        output_path, "w", newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(records[0].keys())
        )

        writer.writeheader()
        writer.writerows(records)

    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()
