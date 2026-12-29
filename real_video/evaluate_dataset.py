"""13.1H-I. Evaluate a single partition and export auditable baseline diagnostics."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from real_video.batch import collect
from real_video.dataset import SPLITS, digest, identifier
from real_video.evaluation_metrics import LIMITS, METHODS, available, detection_counts, measure
from real_video.temporal import intervals, jumps, latency


def read_clip(folder: Path, split: str) -> tuple[dict, list[dict]]:
    """Evaluate the exact snapshot, even if local annotations have since changed."""
    meta = json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
    path = folder/"frames.csv"
    if (meta["clip"] != folder.name or meta["split"] != split
            or digest(path) != meta["frames_sha256"]):
        raise ValueError(f"Inconsistent snapshot for {folder}")
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != meta["video"]["frames"] or any(int(r["frame"]) != i for i, r in enumerate(rows)):
        raise ValueError("Incomplete frame series")
    seen = set()
    for label in meta["labels"]:
        i = label["frame"]
        if (i in seen or not 0 <= i < len(rows) or label["clock"] != rows[i]["clock"]
                or not abs(label["timestamp_s"]-float(rows[i]["timestamp_s"])) <= 1e-6):
            raise ValueError("Invalid label alignment")
        seen.add(i)
    return meta, rows


def accuracy(scores: list[dict]) -> list[dict]:
    """Micro-average over labels within each provenance. Blank means undefined."""
    groups = defaultdict(list)
    for s in scores:
        for scope, key in (("clip", s["clip"]), ("target", s["target"]), ("pooled", "all")):
            groups[scope, key, s["provenance"], s["method"]].append(s)
    output = []
    for (scope, key, source, method), items in groups.items():
        stats = {}
        for field in ("center_mae_px", "center_pct_image", "coverage", "width_ratio",
                      "left_fraction", "right_fraction", "iou", "threshold_mae_px"):
            values = [i[field] for i in items if field in i]
            if values:
                stats[field+"_n"] = len(values)
                stats["mean_"+field] = np.mean(values)
        for limit in LIMITS[method]:
            output.append(dict(scope=scope, group=key, provenance=source, method=method,
                               primary=limit == LIMITS[method][1],
                               **detection_counts(items, limit), **stats))
    return output


def plot_clip(ax, rows: list[dict], scores: list[dict], clip: str) -> None:
    times = [float(r["timestamp_s"]) for r in rows]
    for level, method in enumerate(METHODS):
        ax.scatter([t for t, r in zip(times, rows) if available(r, method)],
                   [level]*sum(available(r, method) for r in rows), marker="|", color="#2366a3")
        for s in scores:
            if s["method"] == method and s["result"] != "skip":
                good = s["result"] in ("match", "negative")
                ax.scatter(s["timestamp_s"], level, marker="o" if good else "x",
                           color="green" if good else "crimson", zorder=3)
    ax.set(yticks=range(3), yticklabels=METHODS, ylim=(-.6, 2.6),
           xlim=(0, times[-1] or 1), title=clip, xlabel="Clip time (s)")
    ax.grid(alpha=.2)


def report(folder: Path, split: str) -> None:
    clips = json.loads((folder/"clips.json").read_text(encoding="utf-8"))
    if not clips or len(set(clips)) != len(clips):
        raise ValueError("Expected distinct clips")
    tables = {k: [] for k in ("scores", "availability", "gaps", "motion", "timing", "statuses")}
    fig, axes = plt.subplots(len(clips), 2, figsize=(12, 2.8*len(clips)), squeeze=False,
                             width_ratios=[2, 1], layout="constrained")
    fig.suptitle("Blue ticks = output    Green dots = correct    Red crosses = incorrect or missed"
                 "    |    Orange line = nominal frame period")
    try:
        for clip, (ax, timing) in zip(clips, axes):
            meta, rows = read_clip(folder/identifier(clip), split)
            video = meta["video"]
            fps = video["fps"]
            info = dict(clip=clip, target=meta["target"])
            scores = [dict(**info, **measure(rows[label["frame"]], label, method, video))
                      for label in meta["labels"] for method in METHODS]
            tables["scores"].extend(scores)
            for method in METHODS:
                summary, gaps = intervals(rows, method, fps)
                tables["availability"].append(dict(**info, **summary))
                tables["gaps"].extend(dict(**info, **g) for g in gaps)
            motion = jumps(rows, video["width"])
            tables["motion"].extend(dict(**info, **m) for m in motion)
            tables["timing"].append(dict(**info, **latency(rows, fps)))
            counts = Counter(r["geometry_status"] for r in rows)
            tables["statuses"].extend(dict(**info, status=k, frames=v) for k, v in counts.items())
            plot_clip(ax, rows, scores, clip)
            timing.plot([float(r["timestamp_s"]) for r in rows],
                        [float(r["paired_ms"]) for r in rows], lw=.9)
            timing.axhline(1000/fps, color="darkorange")
            timing.set(xlabel="Clip time (s)", ylabel="Paired processing (ms)", ylim=(0, None))
        fig.savefig(folder/"overview.png", dpi=125)
    finally:
        plt.close(fig)
    tables["accuracy"] = accuracy(tables["scores"])
    counts = Counter((s["clip"], s["method"], s["provenance"], s["result"]) for s in tables["scores"])
    tables["outcomes"] = [dict(clip=c, method=m, provenance=p, result=r, count=n)
                          for (c, m, p, r), n in counts.items()]
    for name, items in tables.items():
        with (folder/(name+".csv")).open("w", newline="", encoding="utf-8") as out:
            writer = csv.DictWriter(out, fieldnames=list(dict.fromkeys(k for i in items for k in i)) or ["clip"])
            writer.writeheader()
            writer.writerows(items)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/real_video/baseline"))
    parser.add_argument("--split", choices=SPLITS, default="development")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not args.report_only:
        collect(args.output, args.split)
    report(args.output, args.split)
