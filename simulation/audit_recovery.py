"""12.6A. Offline audit of logged decision errors and initial simulated climb."""

import argparse
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

from dynamics.aircraft_state import AircraftConfig
from simulation.compare_closed_loop import _write_csv
from simulation.robustness_report import read

CAMPAIGNS = ("128_4_moderate", "129_2_moderate", "129_2_scatter", "129_2_full")


def number(row: dict, key: str) -> float:
    value = float(row[key])
    if not math.isfinite(value):
        raise ValueError(f"Invalid {key}")
    return value


def climb_metrics(rows: list[dict], dt: float = .05) -> dict:
    """Interpolate the first threshold crossing and bracket the sampled minimum.

    Distance is positive before the threshold. Adjacent samples bracket the
    turn from descent to climb under the single-minimum assumption.
    """
    if len(rows) < 3 or not math.isfinite(dt) or dt <= 0:
        raise ValueError("Incomplete climb or invalid interval")
    t = [number(r, "time_s") for r in rows]
    d = [number(r, "evaluation_distance_m") for r in rows]
    h = [number(r, "evaluation_height_m") for r in rows]
    if any(abs(b-a-dt) > 1e-7 for a, b in zip(t, t[1:])):
        raise ValueError("Discontinuous climb clock")
    low = h.index(min(h))
    if low == 0 or low == len(h)-1 or h[low+1] <= h[low]:
        raise ValueError("Unbracketed climb minimum")
    i = next((j for j in range(1, len(d)) if d[j-1] > 0 >= d[j]), None)
    if i is None or d[0] <= 0:
        raise ValueError("Missing threshold crossing")
    f = d[i-1] / (d[i-1] - d[i])
    crossing = t[i-1] + f*(t[i] - t[i-1])
    margin = crossing - t[low]
    # Retain an unresolved band if the crossing and minimum could overlap.
    order = ("after" if crossing < t[low-1] else
             "before" if crossing > t[low+1] else "unresolved")
    return dict(distance_m=d[0], min_height_m=h[low], loss_m=h[0]-h[low],
                distance_at_min_m=d[low], time_to_min_s=t[low]-t[0],
                time_to_cross_s=crossing-t[0], margin_s=margin, minimum_order=order)


def decision_errors(end: dict, sensor: dict) -> dict:
    """Compare measurements with truth at the decision, never feed errors back."""
    now = number(end, "time_s")
    if abs(now-number(sensor, "time_s")) > 1e-7:
        raise ValueError("Mismatched telemetry clock")
    age = now-number(sensor, "gps_s")
    speed = number(sensor, "airspeed_mps")
    if age < -1e-7 or speed <= 0:
        raise ValueError("Invalid telemetry")
    bank = math.degrees(math.atan(speed*number(sensor, "yaw_rate") / AircraftConfig().gravity))
    return dict(gps_age_s=age, visual_age_s=number(end, "observation_age_s"),
                bank_error_deg=bank-number(end, "truth_roll_deg"),
                distance_error_m=number(end, "guidance_distance_m")-number(end, "truth_distance_m"),
                cross_error_m=number(end, "guidance_cross_track_m")-number(end, "truth_cross_track_m"))


def audit(root: Path) -> list[dict]:
    """Match each GO_AROUND to exactly one sensor tick and its own recovery leg."""
    events = []
    seen = set()
    for r in read(root / "attempts.csv"):
        if r["outcome"] != "GO_AROUND":
            continue
        trial, policy, attempt = r["trial"], r["policy"], r["attempt"]
        key = (trial, policy, attempt)
        if key in seen:
            raise ValueError(f"Duplicate attempt {key}")
        seen.add(key)
        folder = root / policy / trial
        end = read(folder / f"attempt_{attempt}.csv")[-1]
        now = number(end, "time_s")
        telemetry = [s for s in read(folder / "telemetry.csv")
                     if abs(number(s, "time_s")-now) < 1e-7]
        climb = [s for s in read(folder / "recovery.csv")
                 if s["attempt"] == attempt and s["phase"] == "CLIMB"]
        if (len(telemetry) != 1 or not climb or end["termination"] != r["outcome"]
                or end["termination_reason"] != r["reason"]
                or abs(number(r, "end_s")-now) > 1e-7
                or abs(number(climb[0], "time_s")-now) > 1e-7
                or abs(number(climb[0], "evaluation_height_m")-number(end, "truth_altitude_m")) > 1e-7
                or abs(number(climb[0], "evaluation_distance_m")-number(end, "truth_distance_m")) > 1e-7):
            raise ValueError(f"Inconsistent logs {folder} attempt {attempt}")
        events.append(dict(campaign=root.name, trial=trial, policy=policy,
                           attempt=attempt, reason=r["reason"], recovery=r["recovery"],
                           **decision_errors(end, telemetry[0]), **climb_metrics(climb)))
    return events


def report(source: Path, output: Path) -> None:
    events = [event for name in CAMPAIGNS for event in audit(source / name)]
    if not events:
        raise ValueError("No go-arounds found")
    groups = defaultdict(list)
    for event in events:
        for reason in ("All", event["reason"]):
            groups[event["policy"], reason].append(event)
    summary = []
    for (policy, reason), rows in sorted(groups.items()):
        summary.append(dict(policy=policy, reason=reason, count=len(rows),
            sampled_after=sum(r["margin_s"] < 0 for r in rows),
            after=sum(r["minimum_order"] == "after" for r in rows),
            unresolved=sum(r["minimum_order"] == "unresolved" for r in rows),
            median_margin_s=median(r["margin_s"] for r in rows),
            worst_margin_s=min(r["margin_s"] for r in rows),
            median_abs_bank_error_deg=median(abs(r["bank_error_deg"]) for r in rows),
            max_loss_m=max(r["loss_m"] for r in rows)))
    _write_csv(output / "events.csv", sorted(events, key=lambda r: r["margin_s"]))
    _write_csv(output / "summary.csv", summary)
    print(f"Audited {len(events)} go-arounds in {len(CAMPAIGNS)} campaigns")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("results/tracking"))
    parser.add_argument("--output", type=Path, default=Path("results/recovery_audit"))
    args = parser.parse_args()
    report(args.source, args.output)
