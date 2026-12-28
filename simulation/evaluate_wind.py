"""Compare uncompensated approaches in reproducible horizontal winds."""

import argparse
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt

from dynamics.wind import WindProfile
from guidance.test_guidance import SCENARIOS
from simulation.closed_loop_approach import NavigationMode, run_approach, scenario_state
from simulation.compare_closed_loop import _sample_row, _write_csv
from simulation.evaluate_terminal_landing import landing_summary
from simulation.terminal_landing import run_terminal_landing


CASES = {
    "calm": WindProfile(),
    "headwind": WindProfile(along_mps=-3),
    "tailwind": WindProfile(along_mps=3),
    "crosswind": WindProfile(right_mps=3),
    "gust": WindProfile(gust_right_mps=4, start_s=3, duration_s=2),
}


def evaluate(scenario: str, mode: NavigationMode) -> None:
    """Report approach performance and the separate truth-based terminal continuation."""
    directory = Path("results/wind") / scenario / mode.value
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    summaries = []
    for name, wind in CASES.items():
        run = run_approach(scenario_state(scenario), mode, wind=wind)
        rows = []
        for sample in run.samples:
            speed, track = wind.ground_motion(sample.truth, sample.time_s)
            along, right = wind.at(sample.time_s)
            rows.append(dict(
                _sample_row(sample), ground_speed_mps=speed, track_deg=track,
                wind_along_mps=along, wind_right_mps=right,
            ))
        _write_csv(directory / name / "approach.csv", rows)
        landing = run_terminal_landing(run)
        if landing.samples:
            _write_csv(directory / name / "terminal_truth.csv", [
                dict(asdict(sample), phase=sample.phase.value) for sample in landing.samples
            ])
        final = run.samples[-1]
        summaries.append(dict(
            case=name, approach_status=run.termination.value, end_s=final.time_s,
            end_distance_m=final.truth.distance_m, end_cross_m=final.truth.cross_track_m,
            end_height_m=final.truth.altitude_m, end_yaw_deg=final.truth.yaw_deg,
            end_track_deg=track, end_ground_speed_mps=speed,
            **landing_summary(run, landing),
        ))
        print(name, run.termination.value, landing.outcome.value)
        for axis, key, label in zip(axes.flat, (
            "ground_speed_mps", "truth_cross_track_m", "truth_yaw_deg", "track_deg",
        ), ("Ground speed (m/s)", "Cross-track (m)", "Yaw (deg)", "Ground track (deg)")):
            axis.plot([r["time_s"] for r in rows], [r[key] for r in rows], label=name)
            axis.set(xlabel="Time (s)", ylabel=label)
            axis.grid(alpha=0.2)
    axes[0, 0].legend()
    fig.suptitle(f"Approach in wind — {scenario}, {mode.value}")
    _write_csv(directory / "summary.csv", summaries)
    fig.savefig(directory / "evaluation.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=SCENARIOS, default="centered")
    parser.add_argument("--mode", choices=[m.value for m in NavigationMode], default="ground_truth")
    args = parser.parse_args()
    evaluate(args.scenario, NavigationMode(args.mode))
