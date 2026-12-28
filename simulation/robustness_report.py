"""Audit paired simulations, separate first decisions from recovery and plot outcomes."""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

from simulation.compare_closed_loop import _write_csv


def read(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def wilson(k: int, n: int) -> tuple[float, float]:
    """Approximate 95% binomial score interval for descriptive pilot rates."""
    if not 0 <= k <= n or n <= 0:
        raise ValueError("Invalid event count")
    z = 1.959963984540054
    p = k / n
    center = (p + z*z / (2*n)) / (1 + z*z/n)
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return max(0., center - half), min(1., center + half)


def audit_pair(root: Path, key: str) -> None:
    """Require identical first-attempt data until the candidate can withhold a command."""
    base, guard = [root / policy / key for policy in ("baseline", "guarded")]
    a, b = [read(d / "attempt_1.csv") for d in (base, guard)]
    if not b or len(b) > len(a):
        raise ValueError(f"Invalid paired trajectory {key}")
    timing = {"render_ms", "perception_ms", "estimation_ms"}
    stop = {"termination", "termination_reason", "estimated_crossing_s",
            "command_roll_deg", "command_gamma_deg", "command_airspeed_mps"}
    for i, (x, y) in enumerate(zip(a, b)):
        ignored = timing | stop if i == len(b)-1 else timing
        if any(x[k] != y[k] for k in x.keys() - ignored):
            raise ValueError(f"Unmatched states in {key} at tick {i}")
    if len(b) < len(a) and not b[-1]["termination_reason"].startswith("Projected "):
        raise ValueError(f"Unexpected early stop in {key}")
    original, candidate = [read(d / "telemetry.csv") for d in (base, guard)]
    first = [r for r in candidate if float(r["time_s"]) <= float(b[-1]["time_s"])]
    if not first or original[:len(first)] != first:
        raise ValueError(f"Unmatched sensors in {key}")


def pair_rows(root: Path) -> list[dict]:
    inputs = json.loads((root / "plan.json").read_text(encoding="utf-8"))
    rows = read(root / "attempts.csv")
    by_id = {(r["trial"], r["policy"], r["attempt"]): r for r in rows}
    pairs = []
    for index, trial in enumerate(inputs):
        key = f"{index:04d}"
        base, guard = [by_id.pop((key, p, "1")) for p in ("baseline", "guarded")]
        retry = by_id.pop((key, "guarded", "2"), None)
        if bool(retry) != (guard["recovery"] == "RETRY"):
            raise ValueError(f"Missing or unexpected retry in {key}")
        for row in (base, guard, retry):
            if row and (row["surface"], row["lighting"], row["sensor"]) != (
                    trial["scene"]["surface"], trial["scene"]["lighting"], trial["sensor_case"]):
                raise ValueError("Mismatched trial input")
        audit_pair(root, key)
        final = retry or guard
        pairs.append(dict(trial=key, surface=base["surface"], lighting=base["lighting"],
                          sensor=base["sensor"], control=base["control"],
                          baseline=base["outcome"], guarded=guard["outcome"],
                          decision=guard["reason"], recovery=guard["recovery"],
                          retry=retry["outcome"] if retry else "",
                          final=final["recovery"] or final["outcome"],
                          controls_commanded=int(guard["commanded"]) +
                          (int(retry["commanded"]) if retry else 0)))
    if by_id or len(rows) != 2*len(pairs) + sum(bool(p["retry"]) for p in pairs):
        raise ValueError("Unexpected or duplicate attempt")
    return pairs


def report(root: Path) -> None:
    import matplotlib.pyplot as plt

    pairs = pair_rows(root)
    targets = [p for p in pairs if p["control"] == "False"]
    controls = [p for p in pairs if p["control"] == "True"]
    _write_csv(root / "paired.csv", pairs)
    rates = []
    for field in ("all", "sensor", "surface", "lighting"):
        for group in sorted({p.get(field, "targets") for p in targets}):
            sample = [p for p in targets if p.get(field, "targets") == group]
            for policy in ("baseline", "guarded", "final"):
                for event in ("ACCEPTED", "OUTSIDE_LIMITS"):
                    k = sum(p[policy] == event for p in sample)
                    n = len(sample)
                    lo, hi = wilson(k, n)
                    rates.append(dict(field=field, group=group, policy=policy, event=event,
                                      count=k, total=n, fraction=k/n, low=lo, high=hi))
    _write_csv(root / "rates.csv", rates)
    print("Matched targets", len(targets), Counter((p["baseline"], p["guarded"]) for p in targets))
    print("First decisions", Counter(p["decision"] for p in targets))
    print("Recovery", Counter(p["recovery"] for p in targets))
    print("Retries", Counter(p["retry"] for p in targets if p["retry"]))
    print("Mission ends", Counter(p["final"] for p in targets))
    print("Controls", len(controls), "candidate commands", sum(p["controls_commanded"] for p in controls))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    for ax, policies, title in zip(axes, [("baseline", "guarded"), ("final",)],
                                   ["First attempts", "Guarded missions including recovery"]):
        events = sorted({p[k] for k in policies for p in targets})
        for i, policy in enumerate(policies):
            counts = Counter(p[policy] for p in targets)
            bars = ax.barh([j + i*.36 for j in range(len(events))],
                           [counts[e] for e in events], height=.34, label=policy.title(),
                           color=("#28649b", "#16816e")[i])
            ax.bar_label(bars, padding=3)
        ax.set_yticks([j + .18*(len(policies)-1) for j in range(len(events))],
                      [e.replace("_", " ").title() for e in events], fontsize=9)
        ax.set(xlim=(0, len(targets)*1.2), xlabel="Target scenarios", title=title)
        if len(policies) > 1:
            ax.legend(loc="upper right", bbox_to_anchor=(1, -.13), ncol=2)
    fig.savefig(root / "outcomes.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report(parser.parse_args().root)
