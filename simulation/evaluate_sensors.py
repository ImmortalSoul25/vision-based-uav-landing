"""Repeatable 20 Hz sensor experiments with 10 Hz camera capture."""

import argparse
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from simulation.compare_closed_loop import _write_csv, save_approach
from simulation.compare_wind import TRIALS
from simulation.recovery import simulate_mission
from simulation.sensors import Channel, SensorConfig, SensorSuite


TIMED = SensorConfig(gps=Channel(stride=4, delay=2), air=Channel(stride=2, delay=1),
                     camera=Channel(delay=2))
NOISY = replace(TIMED, velocity_std_mps=0.15, position_std_m=0.5,
                air_std_mps=0.2, air_bias_mps=0.5, gamma_std_deg=0.3, rate_std_deg_s=0.4)
CASES = {
    "ideal": None,
    "timed": TIMED,
    "noisy": NOISY,
    "camera_loss": replace(NOISY, camera=Channel(delay=2, outage=(4, 7))),
    "gps_loss": replace(NOISY, gps=Channel(stride=4, delay=2, outage=(4, 7))),
    "air_loss": replace(NOISY, air=Channel(stride=2, delay=1, outage=(4, 7))),
}


def evaluate(case: str, wind: str, seed: int) -> dict:
    config = CASES[case]
    sensors = SensorSuite(replace(config, seed=seed)) if config else None
    mission = simulate_mission(TRIALS[wind], sensors=sensors)
    root = Path("results/sensors") / wind / str(seed) / case
    for number, attempt in enumerate(mission.attempts, 1):
        save_approach(root / f"attempt_{number}.csv", attempt)
    if sensors:
        _write_csv(root / "telemetry.csv", sensors.log)
    if mission.recovery:
        _write_csv(root / "recovery.csv", mission.recovery)
    first = mission.attempts[0]
    valid = [s for s in first.samples if s.navigation and s.command]
    times = [s.time_s for s in valid]
    errors = [s.navigation.distance - s.truth.distance_m for s in valid]
    ages = [s.observation_age_s for s in valid]
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(9, 6), layout="constrained")
    axes[0].plot(times, errors)
    axes[0].set_ylabel("Distance error (m)")
    axes[1].plot(times, ages)
    axes[1].set(xlabel="First approach time (s)", ylabel="Visual age (s)")
    for axis in axes:
        axis.grid(alpha=0.25)
    fig.suptitle(f"{case} / {wind} / {first.reason}")
    fig.savefig(root / "evaluation.png", dpi=120)
    plt.close(fig)
    row = dict(case=case, wind=wind, seed=seed, first_reason=first.reason,
               first_end_s=first.samples[-1].time_s, attempts=len(mission.attempts),
               outcome=mission.outcome, max_command_age_s=max(ages, default=None),
               distance_rmse_m=float(np.sqrt(np.mean(np.square(errors)))) if errors else None)
    print(row, flush=True)
    _write_csv(root / "summary.csv", [row])
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=[*CASES, "all"], default="all")
    parser.add_argument("--wind", choices=TRIALS, default="calm")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.case == "all":
        rows = [evaluate(name, args.wind, args.seed) for name in CASES]
        _write_csv(Path("results/sensors") / args.wind / str(args.seed) / "summary.csv", rows)
    else:
        evaluate(args.case, args.wind, args.seed)
