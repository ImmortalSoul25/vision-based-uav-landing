"""12.6G. Report fixed-command sensitivity separately from closed-loop outcomes."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import median

from simulation.audit_recovery import CAMPAIGNS
from simulation.compare_closed_loop import _write_csv
from simulation.recovery_response import RESPONSES, evaluate
from simulation.robustness_report import read
from simulation.surface_scene import CONTROLS


def event_key(row: dict) -> tuple:
    return tuple(row[k] for k in ("campaign", "policy", "trial", "attempt"))


def screen(rows: list[dict]) -> dict:
    """Require an unambiguous pre-crossing minimum under every tested variant."""
    if (len(rows) != len(RESPONSES) or len({event_key(r) for r in rows}) != 1
            or {r["response"] for r in rows} != {s.name for s in RESPONSES}):
        raise ValueError("Incomplete sensitivity matrix")
    margins = [r["margin_s"] for r in rows if r["margin_s"] is not None]
    return dict(all_before=all(r["minimum_order"] == "before" for r in rows),
                worst_margin_s=min(margins, default=None),
                contact=any(r["status"] == "contact" for r in rows))


def summarize(events: list[dict], runs: list[dict], output: Path) -> None:
    matrix = defaultdict(list)
    for row in runs:
        matrix[event_key(row)].append(row)
    if len(matrix) != len(events):
        raise ValueError("Unmatched event data")
    for event in events:
        event.update(screen(matrix[event_key(event)]))
    _write_csv(output / "events.csv", events)
    _write_csv(output / "responses.csv", runs)
    timing, errors = [], []
    for policy in ["all"] + sorted({e["policy"] for e in events}):
        selected = [e for e in events if policy == "all" or e["policy"] == policy]
        for label in ("bank_error_deg", "observer_error_deg"):
            values = [abs(e[label]) for e in selected]
            errors.append(dict(policy=policy, error=label, n=len(values),
                               rmse_deg=math.sqrt(sum(x*x for x in values)/len(values)),
                               median_abs_deg=median(values), max_abs_deg=max(values),
                               all_before=sum(e["all_before"] for e in selected)))
        for profile in RESPONSES:
            group = [r for r in runs if r["response"] == profile.name
                     and (policy == "all" or r["policy"] == policy)]
            margins = [r["margin_s"] for r in group if r["margin_s"] is not None]
            counts = {key: sum(r["minimum_order"] == key for r in group)
                      for key in ("before", "unresolved", "after", "contact")}
            timing.append(dict(policy=policy, response=profile.name, n=len(group), **counts,
                               median_margin_s=median(margins) if margins else None,
                               max_loss_m=max(r["loss_m"] for r in group),
                               min_height_m=min(r["min_height_m"] for r in group)))
    _write_csv(output / "timing.csv", timing)
    _write_csv(output / "bank.csv", errors)
    plot(timing, output)


def plot(timing: list[dict], output: Path) -> None:
    import matplotlib.pyplot as plt

    rows = [r for r in timing if r["policy"] == "all"]
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    left = [0]*len(rows)
    for name, color in zip(("before", "unresolved", "after", "contact"),
                           ("#12756c", "#e6b85a", "#ad443a", "#442239")):
        widths = [r[name] for r in rows]
        bars = ax.barh(range(len(rows)), widths, left=left, color=color, label=name.title())
        ax.bar_label(bars, labels=[str(n) if n else "" for n in widths], label_type="center",
                     color="black" if name == "unresolved" else "white")
        left = [x+y for x,y in zip(left, widths)]
    ax.set_yticks(range(len(rows)), [f"{p.tau_s:.1f} s response, {p.hold_ticks*50} ms hold"
                                    for p in RESPONSES])
    ax.invert_yaxis()
    ax.set(title="Minimum altitude relative to threshold crossing",
           xlabel="Simulated go-arounds per replay condition")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(.5, -.16))
    fig.savefig(output / "timing.png", dpi=145)
    plt.close(fig)


def closed_loop(root: Path) -> list[dict]:
    """Fail on missing comparisons. Keep navigation loss and controls separate."""
    manifest = json.loads((root / "inputs.json").read_text())
    rows = read(root / "attempts.csv")
    scores = []
    for policy in manifest["profiles"]:
        targets = []
        controls = []
        for i, trial in enumerate(manifest["scenarios"]):
            key = f"{i:04d}"
            group = [r for r in rows if r["trial"] == key and r["policy"] == policy]
            if (not group or group != read(root / policy / key / "scores.csv")
                    or [r["attempt"] for r in group] != (["1", "2"] if group[0]["recovery"] == "RETRY" else ["1"])
                    or any(r["surface"] != trial["scene"]["surface"] for r in group)):
                raise ValueError(f"Incomplete trial {policy}/{key}")
            if trial["scene"]["surface"] in CONTROLS:
                controls.append(group)
            else:
                targets.append(group)
        scores.append(dict(profile=policy, targets=len(targets),
            first=sum(g[0]["outcome"] == "ACCEPTED" for g in targets),
            retries=sum(len(g)>1 for g in targets),
            accepted=sum(g[-1]["outcome"] == "ACCEPTED" for g in targets),
            outside=sum(r["outcome"] == "OUTSIDE_LIMITS" for g in targets for r in g),
            navigation_loss=sum(r["outcome"] == "NAVIGATION_UNAVAILABLE" for g in targets for r in g),
            go_arounds=sum(r["outcome"] == "GO_AROUND" for g in targets for r in g),
            controls=len(controls), false_controls=sum(any(int(r["poses"]) or int(r["commanded"])
                                                          for r in g) for g in controls)))
    return scores


def report(seed: int | None = None) -> None:
    base = Path("results/recovery_validation")
    if seed is None:
        roots = [Path("results/tracking") / name for name in CAMPAIGNS]
        output = base / "historical"
    else:
        output = base / str(seed)
        roots = [output]
        _write_csv(output / "missions.csv", closed_loop(output))
    events, runs = [], []
    for root in roots:
        group, replays = evaluate(root)
        events.extend(group)
        runs.extend(replays)
    summarize(events, runs, output)
    print(f"{len(events)} go-arounds, {len(runs)} replays, {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, help="Fresh campaign seed. Omit for historical audit.")
    report(parser.parse_args().seed)
