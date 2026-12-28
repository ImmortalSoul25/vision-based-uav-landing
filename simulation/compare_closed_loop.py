"""Compare simulated approach modes and export reproducible evaluation data."""

import argparse
import csv
from dataclasses import fields
import math
from pathlib import Path

import numpy as np

from estimation.state_estimator import EstimatorStatus
from guidance.controller import GuidanceConfig
from guidance.test_guidance import SCENARIOS
from simulation.closed_loop_approach import (
    ApproachRun, ApproachSample, NavigationMode, Termination, run_approach, scenario_state,
)

OUTPUT_ROOT = Path("results/closed_loop")


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _sample_row(sample: ApproachSample) -> dict:
    nested = {"truth", "navigation", "raw_pose", "command", "velocity"}
    row = {
        field.name: getattr(sample, field.name)
        for field in fields(sample) if field.name not in nested
    }
    for key in ("perception_mode", "estimator_status"):
        row[key] = row[key].value if row[key] is not None else None
    for prefix, pose in (("raw", sample.raw_pose), ("guidance", sample.navigation)):
        row.update({
            f"{prefix}_distance_m": None if pose is None else pose.distance,
            f"{prefix}_cross_track_m": None if pose is None else pose.cross_track,
            f"{prefix}_altitude_m": None if pose is None else pose.altitude,
            f"{prefix}_yaw_deg": None if pose is None else math.degrees(pose.yaw),
        })
    state = sample.truth
    row.update(
        truth_distance_m=state.distance_m, truth_cross_track_m=state.cross_track_m,
        truth_altitude_m=state.altitude_m, truth_yaw_deg=state.yaw_deg,
        truth_roll_deg=state.roll_deg, truth_gamma_deg=state.gamma_deg,
        truth_airspeed_mps=state.airspeed_mps,
    )
    for key in ("roll_deg", "gamma_deg", "airspeed_mps"):
        row[f"command_{key}"] = getattr(sample.command, key, None)
    return row


def save_approach(path: Path, run: ApproachRun) -> None:
    """Export the run with termination metadata on its final row."""
    rows = [_sample_row(sample) for sample in run.samples]
    for row in rows:
        row.update(termination=None, termination_reason=None)
    rows[-1].update(termination=run.termination.value, termination_reason=run.reason)
    _write_csv(path, rows)


def summarize(
    run: ApproachRun, config: GuidanceConfig, common_end_s: float,
) -> dict:
    """Summarize tracking over a matched time window and arrival separately."""
    final = run.samples[-1]
    state = final.truth
    matched = [s for s in run.samples if s.time_s <= common_end_s]
    commands = [s.command for s in matched if s.time_s < common_end_s and s.command is not None]
    cross = np.array([s.truth.cross_track_m for s in matched])
    slope = math.tan(math.radians(config.glide_angle_deg))
    height = np.array([
        s.truth.altitude_m - config.threshold_height_m - slope * s.truth.distance_m
        for s in matched
    ])
    frames = [s for s in run.samples if s.camera_due]
    latencies = [
        s.render_ms + s.perception_ms + (s.estimation_ms or 0.0)
        for s in frames if s.render_ms is not None
    ]
    navigation_ticks = [s for s in run.samples if s.estimator_status is not None]
    # Original guidance demo criteria, applied to the same post-step final state.
    altitude_error = state.altitude_m - config.threshold_height_m
    within_criteria = (
        run.termination is Termination.THRESHOLD_REACHED
        and abs(state.cross_track_m) <= 1.0
        and abs(state.yaw_deg) <= 5.0
        and abs(state.roll_deg) <= 5.0
        and abs(altitude_error) <= 0.75
    )

    def command_variation(key: str) -> float | None:
        return float(np.abs(np.diff([getattr(c, key) for c in commands])).sum()) if commands else None

    return dict(
        termination=run.termination.value, reason=run.reason, duration_s=final.time_s,
        common_end_s=common_end_s,
        cross_track_rmse_m=float(np.sqrt(np.mean(cross ** 2))),
        glide_path_rmse_m=float(np.sqrt(np.mean(height ** 2))),
        bank_command_variation_deg=command_variation("roll_deg"),
        gamma_command_variation_deg=command_variation("gamma_deg"),
        final_distance_m=state.distance_m, final_cross_track_m=state.cross_track_m,
        final_altitude_m=state.altitude_m, final_yaw_deg=state.yaw_deg,
        final_roll_deg=state.roll_deg, final_gamma_deg=state.gamma_deg,
        threshold_altitude_error_m=altitude_error if run.termination is Termination.THRESHOLD_REACHED else None,
        threshold_criteria_met=within_criteria,
        camera_slots=len(frames), processed_frames=len(latencies),
        metric_pose_availability=sum(s.raw_pose is not None for s in frames) / len(frames) if frames else None,
        estimator_availability=sum(
            s.estimator_status in (EstimatorStatus.TRACKING, EstimatorStatus.PREDICTING)
            for s in navigation_ticks
        ) / len(navigation_ticks) if navigation_ticks else None,
        accepted_corrections=sum(s.correction_accepted is True for s in navigation_ticks),
        rejected_corrections=sum(s.correction_accepted is False for s in navigation_ticks),
        max_observation_age_s=max(
            (s.observation_age_s for s in run.samples if s.observation_age_s is not None),
            default=None,
        ),
        frame_latency_mean_ms=float(np.mean(latencies)) if latencies else None,
        frame_latency_p95_ms=float(np.percentile(latencies, 95)) if latencies else None,
    )


def plot_comparison(
    runs: dict[NavigationMode, ApproachRun], config: GuidanceConfig, path: Path,
) -> None:
    """Plot complete trajectories, including early stops and issued commands."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    top, side, bank, gamma = axes.flat
    start_distance = next(iter(runs.values())).samples[0].truth.distance_m
    distance = np.array([start_distance, 0])
    side.plot(
        -distance,
        config.threshold_height_m + distance * np.tan(np.deg2rad(config.glide_angle_deg)),
        "k--", label="Target",
    )
    top.axhline(0, color="black", linestyle="--", label="Centreline")
    for mode, run in runs.items():
        along = [-s.truth.distance_m for s in run.samples]
        cross = [s.truth.cross_track_m for s in run.samples]
        altitude = [s.truth.altitude_m for s in run.samples]
        line, = top.plot(along, cross, label=mode.value)
        color = line.get_color()
        side.plot(along, altitude, color=color)
        for axis, values in ((top, cross), (side, altitude)):
            axis.scatter(along[-1], values[-1], color=color, marker="x")
        issued = [s for s in run.samples if s.command is not None]
        if issued:
            time = [s.time_s for s in issued] + [run.samples[-1].time_s]
            for axis, key in ((bank, "roll_deg"), (gamma, "gamma_deg")):
                values = [getattr(s.command, key) for s in issued]
                axis.step(time, values + values[-1:], where="post", color=color)
    for axis, ylabel in ((top, "Cross-track (m)"), (side, "Altitude (m)")):
        axis.axvline(0, color="gray", linestyle=":")
        axis.set(xlabel="Along runway (m)", ylabel=ylabel)
        axis.legend()
    bank.set(xlabel="Simulated time (s)", ylabel="Bank command (deg)")
    gamma.set(xlabel="Simulated time (s)", ylabel="Flight-path command (deg)")
    for axis in axes.flat:
        axis.grid(alpha=0.25)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    """Run all three modes by default, or one selected mode."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=SCENARIOS, default="centered")
    parser.add_argument("--mode", type=NavigationMode, choices=list(NavigationMode))
    parser.add_argument("--outage", type=float, nargs=2, metavar=("START_S", "END_S"))
    args = parser.parse_args()
    outage = tuple(args.outage) if args.outage is not None else None
    case = args.scenario
    if outage is not None:
        case += f"_outage_{outage[0]:g}_{outage[1]:g}"

    config = GuidanceConfig()
    modes = [args.mode] if args.mode is not None else list(NavigationMode)
    try:
        runs = {
            mode: run_approach(scenario_state(args.scenario), mode, guidance_config=config, outage=outage)
            for mode in modes
        }
    except ValueError as error:
        parser.error(str(error))
    common_end = min(run.samples[-1].time_s for run in runs.values())
    summaries = []
    for mode, run in runs.items():
        summary = summarize(run, config, common_end)
        summaries.append(dict(mode=mode.value, **summary))
        directory = OUTPUT_ROOT / mode.value / case
        save_approach(directory / "approach.csv", run)
        print(
            f"{mode.value}: {run.termination.value} at {summary['duration_s']:.2f} s "
            f"({run.reason}), threshold criteria met={summary['threshold_criteria_met']}"
        )
    comparison = OUTPUT_ROOT / "comparison" / case
    if args.mode is not None:
        comparison = comparison / args.mode.value
    _write_csv(comparison / "summary.csv", summaries)
    plot_comparison(runs, config, comparison / "evaluation.png")
    print(f"Comparison saved to {comparison}")


if __name__ == "__main__":
    main()
