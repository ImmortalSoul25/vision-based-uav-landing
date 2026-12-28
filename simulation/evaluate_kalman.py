"""Compare estimators with paired sensor seeds and matched first-approach intervals."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from estimation.kalman_estimator import KalmanConfig
from simulation.compare_closed_loop import _write_csv, save_approach
from simulation.compare_wind import TRIALS
from simulation.evaluate_sensors import NOISY
from simulation.recovery import simulate_mission
from simulation.sensors import SensorSuite


def plot_transition(summaries: list[dict], root: Path) -> None:
    """Show signed distances around the last physical crossing of each mission."""
    fig, axes = plt.subplots(len(summaries), 1, figsize=(9, 7), layout="constrained")
    for axis, row in zip(axes, summaries):
        name = row["estimator"]
        if row["physical_crossing_s"] in (None, ""):
            axis.set_title(f"{name}: {row['outcome']}")
            continue
        crossing = float(row["physical_crossing_s"])
        with (root / f"{name}_{row['attempts']}.csv").open(newline="") as stream:
            samples = list(csv.DictReader(stream))[-5:]
        offsets = [1000 * (float(s["time_s"]) - crossing) for s in samples]
        axis.plot(offsets, [float(s["truth_distance_m"]) for s in samples], "o-", label="Simulated distance")
        axis.plot(offsets, [float(s["guidance_distance_m"] or "nan") for s in samples],
                  "x--", label="Navigation estimate")
        for sample in samples:
            if sample["estimated_crossing_s"]:
                axis.axvline(1000 * (float(sample["estimated_crossing_s"]) - crossing),
                             color="tab:orange", linestyle=":", label="Estimated crossing")
        axis.axvline(0, color="black", linewidth=1)
        axis.axhline(0, color="grey", linewidth=0.7)
        axis.set(title=name, ylabel="Distance (m)")
        axis.legend(fontsize=8)
    axes[-1].set_xlabel("Time relative to physical threshold crossing (ms)")
    fig.savefig(root / "handoff.png", dpi=120)
    plt.close(fig)


def evaluate(case: str, seed: int, calibrated: bool = False, transition: bool = False) -> list[dict]:
    root = Path("results/kalman_calibrated" if calibrated else "results/kalman") / str(seed) / case
    if transition:
        root = Path("results/threshold_transition") / str(seed) / case
    gap = (3, 3.5) if case == "gap" else None
    wind = TRIALS["calm" if gap else case]
    missions = {}
    policies = {"fixed": None}
    if calibrated:
        policies["corrected_fixed"] = None
    policies["kalman"] = KalmanConfig(range_noise=calibrated)
    for name, settings in policies.items():
        suite = SensorSuite(replace(NOISY, seed=seed))
        mission = simulate_mission(wind, sensors=suite, kalman=settings, outage=gap,
                                   calibrate_distance=calibrated and name != "fixed",
                                   transition_guard=transition)
        missions[name] = mission
        for i, attempt in enumerate(mission.attempts, 1):
            save_approach(root / f"{name}_{i}.csv", attempt)
        print(case, name, mission.attempts[0].reason, mission.outcome, flush=True)

    common = min(len(m.attempts[0].samples) - 1 for m in missions.values())
    summaries = []
    fig, axes = plt.subplots(4, 1, sharex=True, figsize=(10, 10), layout="constrained")
    for name, mission in missions.items():
        run = mission.attempts[0]
        samples = run.samples[:common]
        times = [s.time_s for s in samples]
        metrics = {}
        for i, key in enumerate(("distance", "cross_track", "altitude", "yaw")):
            unit = "deg" if key == "yaw" else "m"
            if key == "yaw":
                error = np.array([np.degrees(s.navigation.yaw) - s.truth.yaw_deg for s in samples])
                error = (error + 180) % 360 - 180
            else:
                error = np.array([getattr(s.navigation, key) - getattr(s.truth, key + "_m") for s in samples])
            metrics[key + "_rmse_" + unit] = np.sqrt(np.mean(error ** 2)) if samples else None
            axes[i].plot(times, error, label=name)
            axes[i].set_ylabel(f"{key} error ({unit})")
            metrics[key + "_coverage"] = None
            if name == "kalman" and samples:
                bound = 2 * np.array([s.std[i] for s in samples])
                if key == "yaw":
                    bound = np.degrees(bound)
                axes[i].fill_between(times, -bound, bound, color="grey", alpha=0.2, label="±2 model σ")
                metrics[key + "_coverage"] = np.mean(np.abs(error) <= bound)
        crossings = [s.estimated_crossing_s for attempt in mission.attempts for s in attempt.samples
                     if s.estimated_crossing_s is not None]
        handoff = mission.terminal.samples[0].time_s if mission.terminal and mission.terminal.samples else None
        final_hold = mission.attempts[-1].samples[-2:]
        estimated = next((s.estimated_crossing_s for s in final_hold if s.estimated_crossing_s is not None), None)
        summaries.append(dict(
            holds=len(crossings), estimated_crossing_s=estimated, physical_crossing_s=handoff,
            early_ms=1000 * (handoff - estimated) if estimated is not None and handoff is not None else None,
            estimator=name, matched_ticks=common, first_stop_s=run.samples[-1].time_s,
            first_reason=run.reason, attempts=len(mission.attempts), outcome=mission.outcome,
            rejected=sum(s.correction_accepted is False for s in run.samples),
            pending=sum(s.perception_reason == "Awaiting confirmation" for s in run.samples),
            **metrics,
        ))
    axes[0].legend()
    axes[-1].set_xlabel("First approach time (s)")
    fig.suptitle(f"{case} / seed {seed}")
    fig.savefig(root / "comparison.png", dpi=120)
    plt.close(fig)
    _write_csv(root / "summary.csv", summaries)
    if transition:
        plot_transition(summaries, root)
    return summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=[*TRIALS, "gap", "validation"], default="calm")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--calibrated", action="store_true")
    parser.add_argument("--transition", action="store_true")
    args = parser.parse_args()
    if args.case == "validation":
        rows = []
        for seed in (101, 202):
            for case in ("calm", "crosswind", "reversal"):
                for summary in evaluate(case, seed, calibrated=True, transition=args.transition):
                    rows.append(dict(seed=seed, case=case, **summary))
        folder = "threshold_transition" if args.transition else "kalman_calibrated"
        _write_csv(Path("results") / folder / "paired.csv", rows)
    else:
        evaluate(args.case, args.seed, args.calibrated, args.transition)
