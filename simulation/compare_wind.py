"""Paired wind trials. Terminal continuation always uses simulated truth."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from dynamics.wind import WindProfile
from guidance.test_guidance import SCENARIOS
from simulation.closed_loop_approach import NavigationMode, Termination, run_approach, scenario_state
from simulation.compare_closed_loop import _sample_row, _write_csv
from simulation.evaluate_terminal_landing import landing_summary
from simulation.evaluate_wind import CASES
from simulation.terminal_landing import run_terminal_landing


TRIALS = {
    **CASES,
    "reversal": WindProfile(knots=((0, -2, 2), (3, -2, 2), (4, 2, -3), (7, 0, 0))),
    "late_shift": WindProfile(knots=((0, 0, 0), (9, 0, 0), (9.2, -2, 3), (11, 2, -2))),
    "excessive": WindProfile(right_mps=16),
}


def evaluate(scenario: str, mode: NavigationMode) -> None:
    directory = Path("results/wind_compensation") / scenario / mode.value
    summaries = []
    for name, wind in TRIALS.items():
        fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
        for enabled in (False, True):
            policy = "compensated" if enabled else "baseline"
            run = run_approach(scenario_state(scenario), mode, wind=wind, compensate_wind=enabled)
            rows = []
            for sample in run.samples:
                speed, track = wind.ground_motion(sample.truth, sample.time_s)
                along, right = wind.at(sample.time_s)
                estimate = (None, None)
                if sample.velocity and sample.navigation:
                    estimate = sample.velocity.estimate_wind(sample.navigation.yaw)
                rows.append(dict(
                    _sample_row(sample), ground_speed_mps=speed, track_deg=track,
                    estimated_along_mps=estimate[0], estimated_right_mps=estimate[1],
                    wind_along_mps=along, wind_right_mps=right,
                ))
            _write_csv(directory / name / f"{policy}.csv", rows)
            landing = run_terminal_landing(run)
            final = run.samples[-1]
            state = final.truth
            track_ok = (
                run.termination is Termination.THRESHOLD_REACHED
                and abs(state.cross_track_m) <= 1 and abs(track) <= 5
                and abs(state.roll_deg) <= 5 and abs(state.altitude_m - 2) <= 0.75
            )
            summaries.append(dict(
                case=name, policy=policy, approach_status=run.termination.value,
                approach_reason=run.reason, track_criteria_met=track_ok,
                end_s=final.time_s, end_distance_m=state.distance_m,
                end_cross_m=state.cross_track_m, end_height_m=state.altitude_m,
                end_yaw_deg=state.yaw_deg, end_track_deg=track,
                contact_track_deg=landing.touchdown.track_deg if landing.touchdown else None,
                **landing_summary(run, landing),
            ))
            print(name, policy, run.termination.value, landing.outcome.value, flush=True)
            for axis, key, label in zip(axes.flat, (
                "truth_altitude_m", "truth_cross_track_m", "truth_yaw_deg", "track_deg",
            ), ("Height (m)", "Cross-track (m)", "Yaw (deg)", "Ground track (deg)")):
                axis.plot([r["time_s"] for r in rows], [r[key] for r in rows],
                          label=policy, marker="." if len(rows) == 1 else None)
                axis.set(xlabel="Time (s)", ylabel=label)
                axis.grid(alpha=0.2)
        axes[0, 0].legend()
        fig.suptitle(f"{scenario} / {mode.value} / {name}")
        fig.savefig(directory / name / "comparison.png", dpi=120)
        plt.close(fig)
        _write_csv(directory / "summary.csv", summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=SCENARIOS, default="centered")
    parser.add_argument("--mode", choices=[m.value for m in NavigationMode], default="ground_truth")
    args = parser.parse_args()
    evaluate(args.scenario, NavigationMode(args.mode))
