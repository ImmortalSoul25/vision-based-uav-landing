"""Re-run frozen detectors sequentially and cache image-space observations."""

import csv
import json
from pathlib import Path
import platform

import cv2

from real_video.annotations import Annotations
from real_video.annotate_video import paint
from real_video.dataset import REGISTRY, digest, load
from real_video.video_reader import VideoReader
from real_video.visualizer import analyze


def records(split: str) -> list[dict]:
    """Use only explicitly partitioned recorded clips. Ignore synthetic fixtures."""
    selected = []
    for path in sorted(REGISTRY.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["source"] == "recorded" and data["split"] == split:
            selected.append(load(path.stem))
    if not selected:
        raise ValueError("No registered recordings in this partition")
    return selected


def capture(record: dict, folder: Path) -> None:
    """Do not expose labels to detectors. Store fitted lines with their support limits."""
    target = "whole_track" if record["surface"] == "athletic_track" else "runway"
    book = Annotations(record, target)
    path = Path(record["path"])
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "review").mkdir()
    with VideoReader(path) as reader, (folder / "frames.csv").open("w", newline="") as out:
        for f in reader:
            metrics, _, lines = analyze(f.image)
            row = dict(frame=f.index, timestamp_s=f.seconds, clock=f.clock, **metrics)
            for side in ("left", "right"):
                for name in ("a", "b", "y_min", "y_max"):
                    row[side+"_"+name] = lines.get(side, {}).get(name)
            if f.index == 0:
                writer = csv.DictWriter(out, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            if f.index in book.labels:
                label = book.labels[f.index]
                if abs(f.seconds-label["timestamp_s"]) > 1e-6 or f.clock != label["clock"]:
                    raise ValueError("Label clock mismatch")
                width = f.image.shape[1]
                view = paint(f, label, width)
                for line in lines.values():
                    if not isinstance(line, dict) or "y_min" not in line:
                        continue
                    pts = [(round(line["a"]*line[k]+line["b"]), round(line[k]))
                           for k in ("y_min", "y_max")]
                    cv2.line(view, *pts, (45, 45, 255), 4, cv2.LINE_AA)
                if not cv2.imwrite(str(folder/"review"/f"{f.index:06}.jpg"), view):
                    raise OSError("Could not save keyframe")
    if f.index+1 != record["video"]["frames"] or f.image.shape[1::-1] != (
            record["video"]["width"], record["video"]["height"]):
        raise ValueError("Video differs from registration")
    manifest = dict(clip=record["clip"], source_sha256=record["sha256"], split=record["split"],
                    target=target, video=record["video"], labels=list(book.labels.values()),
                    labels_sha256=digest(book.path) if book.path.exists() else None,
                    opencv=cv2.__version__, threads=cv2.getNumThreads(), python=platform.python_version(),
                    frames_sha256=digest(folder/"frames.csv"))
    (folder/"manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(record["clip"], f.index+1, "frames", flush=True)


def collect(folder: Path, split: str) -> None:
    selected = records(split)
    folder.mkdir(parents=True, exist_ok=False)
    for record in selected:
        capture(record, folder / record["clip"])
    (folder/"clips.json").write_text(json.dumps([r["clip"] for r in selected]), encoding="utf-8")
