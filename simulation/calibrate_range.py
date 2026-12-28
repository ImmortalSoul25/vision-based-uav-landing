"""Offline error attribution and fitting for the 90 degree synthetic camera."""

from pathlib import Path
import math
import numpy as np

from perception.hybrid_perception import HybridPerception
from perception.pose_estimation import estimate_pose
from simulation.compare_closed_loop import _write_csv
from simulation.evaluate_visibility import camera_renderer


def collect(seed: int, count: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    renderer = camera_renderer(90).renderer
    camera = renderer.camera
    detector = HybridPerception(camera.K)
    records = []
    for distance in rng.uniform(10, 155, count):
        height = 2 + distance * math.tan(math.radians(5)) + rng.uniform(-0.8, 0.8)
        position = np.array([-distance, rng.uniform(-3, 3), -height])
        angles = rng.uniform(-6, 6), rng.uniform(-4, 1), rng.uniform(-12, 12)
        image, _, _ = renderer.render(position, *angles)
        result, _ = detector.process(image)
        if not result.has_pose:
            continue
        exact, _ = camera.project_world_points(renderer.runway.corners(), position, *angles)
        oracle = estimate_pose(exact, camera.K)
        if oracle is None:
            raise ValueError("Exact corner control failed")
        def width(points):
            return np.linalg.norm(points[2] - points[3])
        records.append(dict(
            truth_m=distance, measured_m=result.pose["distance_to_threshold_m"],
            oracle_error_m=oracle["distance_to_threshold_m"] - distance,
            near_width_error_px=width(result.corners) - width(exact),
        ))
    return records


def main():
    root = Path("results/range_calibration")
    for label, seed, count in (("fit", 731, 200), ("holdout", 947, 100)):
        rows = collect(seed, count)
        _write_csv(root / f"{label}.csv", rows)
        z = np.array([r["measured_m"] for r in rows])
        errors = z - np.array([r["truth_m"] for r in rows])
        if label == "fit":
            coefficient = np.linalg.lstsq(z[:, None] ** 2, errors, rcond=None)[0][0]
            print("coefficient", coefficient)
        residual = errors - coefficient * z ** 2
        print(label, len(rows), "max oracle", max(abs(r["oracle_error_m"]) for r in rows),
              "mean width error", np.mean([r["near_width_error_px"] for r in rows]))
        for lower, upper in [(0, 50), (50, 100), (100, 160), (0, 160)]:
            use = (z >= lower) & (z < upper)
            print(lower, upper, "raw and corrected RMSE", np.sqrt(np.mean(errors[use] ** 2)),
                  np.sqrt(np.mean(residual[use] ** 2)), "bias", np.mean(residual[use]))


if __name__ == "__main__":
    main()
