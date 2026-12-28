"""Compare lateral tracking on matched time windows and audit recovery outcomes."""

import argparse
import csv
import json
import math
from pathlib import Path

from simulation.compare_closed_loop import _write_csv
from simulation.robustness_report import read, wilson
from simulation.surface_scene import CONTROLS

POLICIES = ("guarded", "feedback")


def first_climb(path: Path, attempt: str) -> dict:
    """Truth is used offline to measure continued descent after a go-around."""
    with path.open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream)
                if r["attempt"] == attempt and r["phase"] == "CLIMB"]
    if not rows:
        raise ValueError("Missing climb segment")
    low = min(rows, key=lambda r: float(r["evaluation_height_m"]))
    return dict(low_m=float(low["evaluation_height_m"]),
                distance_at_low_m=float(low["evaluation_distance_m"]),
                loss_m=float(rows[0]["evaluation_height_m"]) - float(low["evaluation_height_m"]),
                delay_s=float(low["time_s"]) - float(rows[0]["time_s"]))


def analyze(root: Path) -> list[dict]:
    """Compare the same draws, allowing states to diverge after the first command."""
    trials = json.loads((root / "inputs.json").read_text())["scenarios"]
    attempts = read(root / "attempts.csv")
    pairs, climbs = [], []
    for i, spec in enumerate(trials):
        key = f"{i:04d}"
        traces = {p: read(root / p / key / "attempt_1.csv") for p in POLICIES}
        first, second = traces.values()
        for k in ("truth_distance_m", "truth_cross_track_m", "truth_yaw_deg",
                  "truth_altitude_m", "raw_distance_m", "raw_cross_track_m"):
            if first[0][k] != second[0][k]:
                raise ValueError(f"Unmatched initial state for {key}")
        n = min(len(first), len(second))
        if any(a["time_s"] != b["time_s"] for a, b in zip(first, second)):
            raise ValueError("Mismatched simulation clocks")
        scene = spec["scene"]
        control = scene["surface"] in CONTROLS
        row = dict(trial=key, surface=scene["surface"], lighting=scene["lighting"],
                   control=control, ticks=n)
        for policy, trace in traces.items():
            folder = root / policy / key
            scores = read(folder / "scores.csv")
            logged = [r for r in attempts if r["policy"] == policy and r["trial"] == key]
            if scores != logged or len(scores) != 1 + int(scores[0]["recovery"] == "RETRY"):
                raise ValueError("Missing or duplicate attempt")
            for s in scores:
                if s["surface"] != scene["surface"] or s["sensor"] != spec["sensor_case"]:
                    raise ValueError("Mismatched scenario")
                if s["max_command_age_s"] and float(s["max_command_age_s"]) > .9000001:
                    raise ValueError("Visual freshness limit exceeded")
                if s["outcome"] == "GO_AROUND":
                    end = read(folder / ("attempt_" + s["attempt"] + ".csv"))[-1]
                    climbs.append(dict(trial=key, policy=policy, attempt=s["attempt"],
                                       reason=s["reason"], distance_m=float(end["truth_distance_m"]),
                                       **first_climb(folder / "recovery.csv", s["attempt"])))
            row[policy + "_first"] = scores[0]["outcome"]
            row[policy + "_reason"] = scores[0]["reason"]
            row[policy + "_last"] = scores[-1]["recovery"] or scores[-1]["outcome"]
            row[policy + "_retry"] = len(scores) == 2
            row[policy + "_outside"] = any(s["outcome"] == "OUTSIDE_LIMITS" for s in scores)
            row[policy + "_false"] = control and any(int(s["poses"]) or int(s["commanded"]) for s in scores)
            row[policy + "_rms_m"] = math.sqrt(sum(float(t["truth_cross_track_m"])**2
                                                    for t in trace[:n]) / n)
        pairs.append(row)
    _write_csv(root / "matched.csv", pairs)
    if climbs:
        _write_csv(root / "climbs.csv", climbs)
    targets = [r for r in pairs if not r["control"]]
    summary = []
    for p in POLICIES:
        final = sum(r[p+"_last"] == "ACCEPTED" for r in targets)
        lo, hi = wilson(final, len(targets))
        events = [r for r in climbs if r["policy"] == p]
        summary.append(dict(policy=p, targets=len(targets),
            first=sum(r[p+"_first"] == "ACCEPTED" for r in targets),
            retries=sum(r[p+"_retry"] for r in targets), final=final, low=lo, high=hi,
            outside=sum(r[p+"_outside"] for r in targets),
            false_controls=sum(r[p+"_false"] for r in pairs),
            mean_rms_m=sum(r[p+"_rms_m"] for r in targets)/len(targets),
            go_arounds=len(events), early=sum(r["reason"] == "Projected corridor miss" for r in events),
            low_after_threshold=sum(r["distance_at_low_m"] < 0 for r in events),
            min_distance_m=min((r["distance_m"] for r in events), default=None),
            min_height_m=min((r["low_m"] for r in events), default=None),
            max_loss_m=max((r["loss_m"] for r in events), default=None)))
    _write_csv(root / "summary.csv", summary)
    return summary


def plot(roots: list[Path]) -> None:
    import matplotlib.pyplot as plt

    results = [analyze(root) for root in roots]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    for ax, field, title in zip(axes, ("mean_rms_m", "final"),
                                 ("Mean paired cross-track RMSE (m)", "Missions meeting arrival limits (%)")):
        for i, label in enumerate(("Previous guarded", "Lateral feedback")):
            data = [r[i][field] if field != "final" else 100*r[i][field]/r[i]["targets"]
                    for r in results]
            bars = ax.barh([j + i*.36 for j in range(len(data))], data, .34,
                           label=label, color=("#43658b", "#108477")[i])
            ax.bar_label(bars, fmt="%.2f" if field != "final" else "%.0f", padding=3)
        ax.set_yticks([j+.18 for j in range(len(roots))], [r.name for r in roots])
        ax.set_title(title)
        ax.set_xlim(0, max(1, ax.get_xlim()[1])*1.14)
    axes[0].legend(loc="upper center", bbox_to_anchor=(.5, -.05), ncol=2)
    fig.savefig(roots[0].parent / "comparison.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+")
    plot(parser.parse_args().roots)
