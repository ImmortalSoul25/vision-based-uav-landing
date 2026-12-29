"""Paired development comparison against a frozen 13.1 snapshot."""

import argparse
from collections import Counter
import csv
from dataclasses import asdict
import json
import platform
from pathlib import Path
from time import perf_counter

import cv2
import matplotlib.pyplot as plt
import numpy as np

from perception.surface_detector import SurfaceDetector
from real_video.annotations import Annotations
from real_video.annotate_video import paint
from real_video.dataset import digest, identifier, load
from real_video.evaluate_dataset import accuracy, read_clip
from real_video.evaluation_metrics import measure
from real_video.temporal import intervals, jumps, latency
from real_video.video_reader import VideoReader


def audit(image: np.ndarray, label: dict) -> dict:
    """Check geometry and sample colour contrast across native-resolution draft strokes."""
    values = {}
    spans = []
    for side in ("left", "right"):
        p = np.asarray(label[side], float)
        if not len(p):
            continue
        if p[0, 1] > p[-1, 1]:
            p = p[::-1]
        if np.any(np.diff(p[:, 1]) <= 0):
            return dict(audit="non_monotone")
        spans.append(p)
        samples = []
        for a, b in zip(p, p[1:]):
            normal = (b-a)[::-1]*[-1, 1]/np.linalg.norm(b-a)
            offsets = normal*image.shape[1]/100
            for point in np.linspace(a, b, 21)[1:-1]:
                pair = np.rint([point-offsets, point+offsets]).astype(int)
                if (pair >= 0).all() and (pair < image.shape[1::-1]).all():
                    colors = image[pair[:, 1], pair[:, 0]].astype(float)
                    samples.append(np.linalg.norm(colors[0]-colors[1]))
        values[side+"_contrast"] = float(np.median(samples)) if samples else 0.
    if len(spans) < 2:
        return dict(audit="missing", **values)
    lo, hi = max(p[0, 1] for p in spans), min(p[-1, 1] for p in spans)
    if hi <= lo:
        return dict(audit="no_shared_rows", **values)
    left, right = [np.interp(np.arange(lo, hi+1), p[:, 1], p[:, 0]) for p in spans]
    if np.any(right <= left):
        return dict(audit="crossed", **values)
    return dict(audit="weak_contrast" if min(values.values()) < 20 else "measurable", **values)


def check_source(meta: dict, record: dict, book: Annotations) -> None:
    if (record["source"] != "recorded" or record["split"] != "development"
            or record["sha256"] != meta["source_sha256"] or record["video"] != meta["video"]
            or list(book.labels.values()) != meta["labels"]
            or (digest(book.path) if book.path.exists() else None) != meta["labels_sha256"]):
        raise ValueError("Source or labels differ from baseline. Make a new paired snapshot.")


def compare_clip(base: Path, out: Path, tables: dict) -> None:
    clip = base.name
    meta, frozen = read_clip(base, "development")
    record = load(clip)
    book = Annotations(record, meta["target"])
    check_source(meta, record, book)
    detector = SurfaceDetector()
    rows = []
    checks = {}
    folder = out/clip
    folder.mkdir()
    with VideoReader(Path(record["path"])) as reader:
        for f in reader:
            if (f.index >= len(frozen) or frozen[f.index]["clock"] != f.clock
                    or abs(float(frozen[f.index]["timestamp_s"])-f.seconds) > 1e-6):
                raise ValueError("Decoder clock mismatch")
            start = perf_counter()
            info, lines = detector.process(f.image, f.seconds)
            row = dict(clip=clip, frame=f.index, timestamp_s=f.seconds,
                       surface_ms=1000*(perf_counter()-start), **info)
            for side, fit in lines.items():
                row.update({side+"_"+key: value for key, value in fit.items()})
            rows.append(row)
            if f.index in book.labels:
                label = book.labels[f.index]
                checks[f.index] = audit(f.image, label)
                view = paint(f, label, f.image.shape[1])
                for fit in lines.values():
                    pts = [(round(fit["a"]*fit[k]+fit["b"]), round(fit[k])) for k in ("y_min", "y_max")]
                    cv2.line(view, *pts, (40, 40, 255), 4, cv2.LINE_AA)
                if not cv2.imwrite(str(folder/f"{f.index:06}.jpg"), view):
                    raise OSError("Cannot write review frame")
    if len(rows) != len(frozen):
        raise ValueError("Incomplete decode")
    tables["frames"].extend(rows)
    fps = meta["video"]["fps"]
    timing = latency([dict(paired_ms=r["surface_ms"]) for r in rows], fps)
    timing["surface_fps"] = timing.pop("paired_fps")
    tables["timing"].append(dict(clip=clip, **timing))
    for model, data in (("baseline", frozen), ("surface", rows)):
        tag = dict(clip=clip, model=model)
        summary, gaps = intervals(data, "edges", fps)
        tables["availability"].append(dict(**tag, **summary))
        tables["gaps"].extend(dict(**tag, **g) for g in gaps)
        tables["motion"].extend(dict(**tag, **j) for j in jumps(data, meta["video"]["width"]))
        for label in book.labels.values():
            i = label["frame"]
            score = measure(data[i], label, "edges", meta["video"])
            tables["scores"].append(dict(**tag, target=meta["target"], **score, **checks[i]))
    print(clip, len(rows), Counter(r["geometry_status"] for r in rows), flush=True)


def compare(base: Path, out: Path) -> None:
    clips = json.loads((base/"clips.json").read_text(encoding="utf-8"))
    if not clips or len(set(clips)) != len(clips):
        raise ValueError("Expected distinct clips")
    out.mkdir(parents=True, exist_ok=False)
    tables = {k: [] for k in ("frames", "availability", "gaps", "motion", "timing", "scores", "accuracy")}
    for clip in clips:
        compare_clip(base/identifier(clip), out, tables)
    for model in ("baseline", "surface"):
        scores = [s for s in tables["scores"] if s["model"] == model]
        for subset, selected in (("original", scores), ("shared_rows", [
                s for s in scores if s["audit"] in ("measurable", "weak_contrast")
                or s["visibility"] == "absent"])):
            for item in accuracy(selected):
                tables["accuracy"].append(dict(model=model, subset=subset, **item))
    for name, values in tables.items():
        with (out/(name+".csv")).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for v in values for k in v)) or ["clip"])
            writer.writeheader()
            writer.writerows(values)
    manifest = dict(config=asdict(SurfaceDetector().config), python=platform.python_version(),
                    opencv=cv2.__version__, threads=cv2.getNumThreads(),
                    snapshots={c: digest(base/c/"manifest.json") for c in clips})
    (out/"run.json").write_text(json.dumps(manifest, indent=2))
    fig, axes = plt.subplots(len(clips), 1, figsize=(10, 2*len(clips)), squeeze=False, layout="constrained")
    for clip, (ax,) in zip(clips, axes):
        for level, model in enumerate(("baseline", "surface")):
            for s in tables["scores"]:
                if s["model"] == model and s["clip"] == clip:
                    marker, color = {"match": ("o", "seagreen"), "skip": ("|", "gray"),
                                     "miss": ("x", "black")}.get(s["result"], ("s", "crimson"))
                    ax.scatter(s["timestamp_s"], level, marker=marker, color=color)
        ax.set(title=clip, xlabel="Time (s)", yticks=[0, 1], yticklabels=["13.1", "13.2"], ylim=(-.5, 1.5))
    fig.suptitle("Draft labels   |   Green circle = match    Red square = misplaced    X = missing    Tick = skipped")
    fig.savefig(out/"comparison.png")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path("results/real_video/baseline"))
    parser.add_argument("--output", type=Path, default=Path("results/real_video/phase_a"))
    args = parser.parse_args()
    compare(args.baseline, args.output)
