"""Paired image and closed-loop experiments on synthetic landing strips."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from estimation.range_calibration import correct_distance
from perception.hybrid_perception import HybridPerception, PerceptionConfig
from simulation.closed_loop_approach import run_approach, scenario_state
from simulation.compare_closed_loop import _write_csv, save_approach
from simulation.onboard_renderer import OnboardRunwayRenderer
from simulation.recovery import RecoveryConfig
from simulation.surface_scene import CONTROLS, LIGHTING, SURFACES, Scene, SurfaceRenderer


ROOT = Path("results/surfaces")


def detectors(renderer):
    return {
        name: HybridPerception(renderer.camera.K, PerceptionConfig(use_surroundings=enabled))
        for name, enabled in (("baseline", False), ("contrast", True))
    }


def evaluate_views(seed: int):
    """Present identical images to both detectors, including no-threshold controls."""
    root = ROOT / str(seed) / "views"
    root.mkdir(parents=True, exist_ok=True)
    records = []
    summaries = []
    for surface in SURFACES + CONTROLS:
        for lighting in LIGHTING:
            renderer = SurfaceRenderer(Scene(surface, lighting, seed))
            pipelines = detectors(renderer)
            views = []
            for distance in (150, 110, 75, 45, 25, 15, 7):
                for offset, yaw, roll in ((0, 0, 0), (2, -10, 4)):
                    image, _, _ = renderer.render(
                        [-distance, offset, -(2 + distance * np.tan(np.deg2rad(5)))],
                        roll_deg=roll, pitch_deg=-2, yaw_deg=yaw,
                    )
                    if distance == 45 and offset == 0:
                        if not cv2.imwrite(str(root / f"{surface}_{lighting}.png"), image):
                            raise OSError("Image export failed")
                    for method, pipeline in pipelines.items():
                        result, _ = pipeline.process(image)
                        row = dict(surface=surface, lighting=lighting, method=method,
                                   distance_m=distance, offset_m=offset, yaw_deg=yaw,
                                   mode=result.mode.value, pose=result.has_pose,
                                   false_pose=surface in CONTROLS and result.has_pose,
                                   error_m=None, corrected_error_m=None, lateral_error_m=None)
                        if result.has_pose and surface in SURFACES:
                            measured = result.pose["distance_to_threshold_m"]
                            row.update(error_m=measured - distance,
                                       corrected_error_m=correct_distance(measured) - distance,
                                       lateral_error_m=result.pose["cross_track_error_m"] - offset)
                        views.append(row)
            records.extend(views)
            for method in pipelines:
                group = [r for r in views if r["method"] == method]
                valid = [r for r in group if r["error_m"] is not None]
                summary = dict(surface=surface, lighting=lighting, method=method, frames=len(group),
                               poses=sum(r["pose"] for r in group),
                               false_poses=sum(r["false_pose"] for r in group))
                for key in ("error_m", "corrected_error_m", "lateral_error_m"):
                    summary["rmse_" + key] = np.sqrt(np.mean([r[key] ** 2 for r in valid])) if valid else None
                summaries.append(summary)
        print(surface, "done", flush=True)
    _write_csv(root / "measurements.csv", records)
    _write_csv(root / "summary.csv", summaries)


def report_views(seed: int) -> None:
    """Plot pose counts and compare errors on identical successful views."""
    import matplotlib.pyplot as plt

    root = ROOT / str(seed) / "views"
    with (root / "measurements.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), layout="constrained")
    methods = ("baseline", "contrast")
    groups = [[r for r in rows if r["method"] == m and r["surface"] in SURFACES]
              for m in methods]
    paired = [(a, b) for a, b in zip(*groups) if a["error_m"] and b["error_m"]]
    metrics = []
    for i, (ax, method, group) in enumerate(zip(axes, methods, groups)):
        counts = np.array([[sum(r["surface"] == surface and r["lighting"] == light
                                and r["pose"] == "True" for r in group)
                            for light in LIGHTING] for surface in SURFACES])
        ax.imshow(counts, vmin=0, vmax=14, cmap="Blues")
        ax.set_xticks(range(len(LIGHTING)), LIGHTING)
        ax.set_yticks(range(len(SURFACES)), SURFACES)
        ax.set_title(f"{method.title()} · {counts.sum()} / {len(group)}")
        for (y, x), count in np.ndenumerate(counts):
            ax.text(x, y, str(count), ha="center", va="center",
                    color="white" if count >= 8 else "black")
        for subset, sample in [("all", group), ("paired", [pair[i] for pair in paired]),
                               *((s, [r for r in group if r["surface"] == s]) for s in SURFACES)]:
            valid = [r for r in sample if r["error_m"]]
            record = dict(method=method, subset=subset, views=len(sample), poses=len(valid))
            for key in ("error_m", "corrected_error_m", "lateral_error_m"):
                errors = np.array([float(r[key]) for r in valid])
                record["rmse_" + key] = np.sqrt(np.mean(errors ** 2)) if valid else None
            metrics.append(record)
    fig.suptitle("Full poses per 14 synthetic views")
    fig.savefig(root / "availability.png", dpi=150)
    plt.close(fig)
    _write_csv(root / "pooled.csv", metrics)


def evaluate_loop(seed: int, lighting: str) -> None:
    root = ROOT / str(seed) / "loop" / lighting
    rows = []
    for surface in SURFACES + CONTROLS:
        renderer = SurfaceRenderer(Scene(surface, lighting, seed))
        for method, pipeline in detectors(renderer).items():
            run = run_approach(
                scenario_state("centered"), "filtered_vision", compensate_wind=True,
                renderer=OnboardRunwayRenderer(renderer), process_image=pipeline.process,
                monitor=RecoveryConfig().monitor, transition_guard=True,
            )
            save_approach(root / f"{surface}_{method}.csv", run)
            final = run.samples[-1]
            rows.append(dict(surface=surface, method=method, outcome=run.termination.value,
                             reason=run.reason, time_s=final.time_s, distance_m=final.truth.distance_m,
                             cross_m=final.truth.cross_track_m, height_m=final.truth.altitude_m,
                             accepted=sum(s.correction_accepted is True for s in run.samples)))
            print(surface, method, run.termination.value, run.reason, flush=True)
            _write_csv(root / "summary.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=41)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--loop", choices=LIGHTING)
    action.add_argument("--report", action="store_true", help="Replot existing view measurements")
    args = parser.parse_args()
    if args.loop:
        evaluate_loop(args.seed, args.loop)
    elif args.report:
        report_views(args.seed)
    else:
        evaluate_views(args.seed)
        report_views(args.seed)
