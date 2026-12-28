"""Evaluate a truth-guided approach through simulated touchdown and rollout."""

import argparse
from dataclasses import asdict
import math
from pathlib import Path

from guidance.controller import GuidanceConfig
from guidance.test_guidance import SCENARIOS
from simulation.closed_loop_approach import ApproachRun, NavigationMode, run_approach, scenario_state
from simulation.compare_closed_loop import _write_csv, save_approach, summarize
from simulation.runway_world import RunwayWorld
from simulation.terminal_landing import LandingConfig, LandingPhase, LandingRun, run_terminal_landing


OUTPUT_ROOT = Path("results/terminal_landing")


def landing_summary(approach: ApproachRun, landing: LandingRun) -> dict:
    end = landing.samples[-1] if landing.samples else None
    contact = landing.touchdown
    flare = next((sample for sample in landing.samples if sample.phase is LandingPhase.FLARE), None)
    approach_metrics = summarize(approach, GuidanceConfig(), approach.samples[-1].time_s)
    return dict(
        outcome=landing.outcome.value,
        reason=landing.reason,
        threshold_criteria_met=approach_metrics["threshold_criteria_met"],
        handoff_time_s=landing.samples[0].time_s if end else None,
        flare_time_s=flare.time_s if flare else None,
        flare_height_m=flare.altitude_m if flare else None,
        touchdown_time_s=contact.time_s if contact else None,
        touchdown_along_m=contact.along_runway_m if contact else None,
        touchdown_cross_track_m=contact.cross_track_m if contact else None,
        touchdown_sink_mps=-contact.vertical_speed_mps if contact else None,
        touchdown_airspeed_mps=contact.airspeed_mps if contact else None,
        touchdown_ground_speed_mps=contact.ground_speed_mps if contact else None,
        touchdown_yaw_deg=contact.yaw_deg if contact else None,
        touchdown_roll_deg=contact.roll_deg if contact else None,
        final_along_m=end.along_runway_m if end else None,
        final_cross_track_m=end.cross_track_m if end else None,
        final_ground_speed_mps=end.ground_speed_mps if end else None,
        rollout_distance_m=(
            math.hypot(
                end.along_runway_m - contact.along_runway_m,
                end.cross_track_m - contact.cross_track_m,
            )
            if contact and end.phase is LandingPhase.ROLLOUT else None
        ),
    )


def plot_landing(approach: ApproachRun, landing: LandingRun, runway: RunwayWorld, path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    side, top, speed, vertical = axes.flat
    fig.suptitle(landing.outcome.value.replace("_", " ").title())
    start = landing.samples[0].time_s if landing.samples else float("inf")
    incoming = [sample for sample in approach.samples if sample.time_s < start]
    side.plot(
        [-sample.truth.distance_m for sample in incoming],
        [sample.truth.altitude_m for sample in incoming],
        color="0.5", label="Approach",
    )
    side.axhline(0, color="black", linewidth=1)
    top.fill_between([0, runway.length], -runway.width / 2, runway.width / 2, color="0.9")
    top.axhline(0, color="0.5", linestyle=":")
    for phase in LandingPhase:
        segment = [sample for sample in landing.samples if sample.phase is phase]
        if not segment:
            continue
        x = [sample.along_runway_m for sample in segment]
        time = [sample.time_s for sample in segment]
        line, = side.plot(x, [sample.altitude_m for sample in segment], ".-", label=phase.value.title())
        style = dict(color=line.get_color(), marker=".", linestyle="-")
        top.plot(x, [sample.cross_track_m for sample in segment], **style)
        speed.plot(time, [sample.ground_speed_mps for sample in segment], **style)
        vertical.plot(time, [sample.vertical_speed_mps for sample in segment], **style)
    side.axvline(0, color="0.5", linestyle=":")
    side.set(xlabel="Along runway (m)", ylabel="Height (m)")
    top.set(xlabel="Along runway (m)", ylabel="Cross-track (m)")
    speed.set(xlabel="Simulated time (s)", ylabel="Horizontal speed (m/s)")
    vertical.set(xlabel="Simulated time (s)", ylabel="Vertical speed (m/s)")
    side.legend()
    for axis in axes.flat:
        axis.grid(alpha=0.2)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=[*SCENARIOS, "all"], default="centered")
    parser.add_argument(
        "--case", choices=["nominal", "short_runway", "late_flare", "low_sink_limit"],
        default="nominal",
    )
    args = parser.parse_args()
    runway = RunwayWorld(length=40.0) if args.case == "short_runway" else RunwayWorld()
    config = {
        "late_flare": LandingConfig(flare_height_m=0.1),
        "low_sink_limit": LandingConfig(max_touchdown_sink_mps=0.2),
    }.get(args.case, LandingConfig())

    rows = []
    for name in SCENARIOS if args.scenario == "all" else [args.scenario]:
        approach = run_approach(scenario_state(name), NavigationMode.GROUND_TRUTH)
        landing = run_terminal_landing(approach, runway=runway, config=config)
        directory = OUTPUT_ROOT / args.case / name
        save_approach(directory / "approach.csv", approach)
        if landing.samples:
            _write_csv(directory / "landing.csv", [
                dict(asdict(sample), phase=sample.phase.value) for sample in landing.samples
            ])
        summary = landing_summary(approach, landing)
        rows.append(dict(scenario=name, **summary))
        _write_csv(directory / "summary.csv", [summary])
        plot_landing(approach, landing, runway, directory / "evaluation.png")
        print(f"{name}: {landing.outcome.value} ({landing.reason})")
    if args.scenario == "all":
        _write_csv(OUTPUT_ROOT / args.case / "summary.csv", rows)


if __name__ == "__main__":
    main()
