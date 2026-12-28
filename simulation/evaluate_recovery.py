"""Run visibility, go-around and terminal alignment scenarios."""

import argparse
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt

from simulation.compare_closed_loop import _write_csv, save_approach
from simulation.compare_wind import TRIALS
from simulation.recovery import RecoveryConfig, simulate_mission
from simulation.terminal_landing import run_terminal_landing


CASES = {
    "crosswind": ("crosswind", {}),
    "late_shift": ("late_shift", {}),
    "loss": ("calm", {"outage": (4, 7)}),
    "persistent": ("calm", {"outage": (4, 300)}),
    "gps_loss": ("calm", {"outage": (4, 7), "gps_available": lambda t: t < 6}),
    "circuit_only": ("calm", {"outage": (4, 7), "config": RecoveryConfig(max_retries=0)}),
    "calm": ("calm", {}),
    "excessive": ("excessive", {}),
}


def evaluate(case: str) -> dict:
    wind, options = CASES[case]
    mission = simulate_mission(TRIALS[wind], **options)
    root = Path("results/recovery") / case
    fig, (top, side) = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for index, run in enumerate(mission.attempts, 1):
        save_approach(root / f"attempt_{index}.csv", run)
        top.plot([-s.truth.distance_m for s in run.samples], [s.truth.cross_track_m for s in run.samples],
                 label=f"Attempt {index}", linewidth=3)
        side.plot([s.time_s for s in run.samples], [s.truth.altitude_m for s in run.samples])
        circuit = [r for r in mission.recovery if r["attempt"] == index]
        if circuit:
            top.plot([r["along_m"] for r in circuit], [r["cross_m"] for r in circuit],
                     label=f"GPS circuit {index}")
            side.plot([r["time_s"] for r in circuit], [r["height_m"] for r in circuit])
    if mission.recovery:
        _write_csv(root / "recovery.csv", mission.recovery)
    contact = None
    original = None
    if mission.terminal:
        original = run_terminal_landing(mission.attempts[-1])
        contact = mission.terminal.touchdown
        samples = mission.terminal.samples
        if samples:
            _write_csv(root / "terminal.csv", [dict(asdict(s), phase=s.phase.value) for s in samples])
            top.plot([s.along_runway_m for s in samples], [s.cross_track_m for s in samples], label="Terminal")
            side.plot([s.time_s for s in samples], [s.altitude_m for s in samples])
    top.set(xlabel="Along runway (m)", ylabel="Cross-track (m)")
    top.legend()
    side.set(xlabel="Time (s)", ylabel="Altitude (m)")
    fig.suptitle(f"{case} / {mission.outcome}")
    fig.savefig(root / "mission.png", dpi=120)
    plt.close(fig)
    row = dict(
        case=case, attempts=len(mission.attempts), first_reason=mission.attempts[0].reason,
        first_end_s=mission.attempts[0].samples[-1].time_s,
        retry_s=mission.attempts[1].samples[0].time_s if len(mission.attempts) > 1 else None,
        outcome=mission.outcome, original_terminal=original.outcome.value if original else None,
        original_yaw_deg=original.touchdown.yaw_deg if original and original.touchdown else None,
        contact_yaw_deg=contact.yaw_deg if contact else None,
        contact_slip_deg=contact.sideslip_deg if contact else None,
        side_speed_mps=contact.side_speed_mps if contact else None,
    )
    _write_csv(root / "summary.csv", [row])
    print(row, flush=True)
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=[*CASES, "all"], default="all")
    args = parser.parse_args()
    if args.case == "all":
        _write_csv(Path("results/recovery/summary.csv"), [evaluate(name) for name in CASES])
    else:
        evaluate(args.case)
