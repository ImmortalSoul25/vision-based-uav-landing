"""Register, inspect and compare local footage without estimating metric pose."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from real_video.dataset import SPLITS, load, register
from real_video.video_reader import VideoReader, inspect_video
from real_video.visualizer import METHODS, analyze, overlay

OUTPUT = Path("results/real_video")


def panels(image: np.ndarray, label: str) -> tuple[dict, dict]:
    analysis = analyze(image)
    views = {m.lower(): overlay(image, m, analysis, label) for m in METHODS}
    views["comparison"] = np.hstack(list(views.values()))
    return analysis[0], views


def evaluate(record: dict, output: Path) -> dict:
    """Stream images once and write silent, nominal-rate review copies."""
    output.mkdir(parents=True, exist_ok=False)
    writers = {}
    counts = dict(frames=0, HSV=0, Contrast=0, geometry=0, fallback_frames=0)
    with VideoReader(Path(record["path"])) as reader, (output / "measurements.csv").open(
            "w", newline="", encoding="utf-8") as stream:
        try:
            for frame in reader:
                label = f"{record['source']}  #{frame.index}  {frame.seconds:.3f}s"
                metrics, views = panels(frame.image, label)
                row = dict(frame=frame.index, timestamp_s=frame.seconds, clock=frame.clock, **metrics)
                if frame.index == 0:
                    table = csv.DictWriter(stream, fieldnames=list(row))
                    table.writeheader()
                table.writerow(row)
                counts["frames"] += 1
                counts["fallback_frames"] += frame.clock == "nominal_fps"
                counts["geometry"] += metrics["center_x"] is not None
                for m in METHODS:
                    counts[m] += metrics[m+"_candidate"]
                for name, image in views.items():
                    if name not in writers:
                        path = output / (name+".mp4")
                        writers[name] = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                                                        reader.fps, image.shape[1::-1])
                        if not writers[name].isOpened():
                            raise OSError(f"Cannot encode {path}")
                    writers[name].write(image)
        finally:
            for writer in writers.values():
                writer.release()
    if counts["frames"] != record["video"]["frames"]:
        raise ValueError("Decoded frame count differs from registration")
    for name in writers:
        if inspect_video(output / (name+".mp4"))["frames"] != counts["frames"]:
            raise OSError(f"Incomplete {name} video")
    summary = dict(clip=record["clip"], sha256=record["sha256"], source=record["source"],
                   flight=record["flight"], split=record["split"], surface=record["surface"],
                   video=record["video"], metric_pose=False, opencv=cv2.__version__, **counts)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def photos(folder: Path, output: Path) -> list[dict]:
    """Inspect existing stills separately from temporal recordings."""
    paths = sorted(folder.glob("*.jpg"))
    if not paths:
        raise ValueError("No JPEG images found")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Cannot read {path}")
        row, views = panels(image, path.stem[:20])
        rows.append(dict(image=path.name, **row))
        if not cv2.imwrite(str(output / (path.stem+".png")), views["comparison"]):
            raise OSError("Cannot save comparison")
    with (output / "measurements.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    reg = sub.add_parser("register")
    reg.add_argument("clip")
    reg.add_argument("path", type=Path)
    reg.add_argument("--flight", required=True)
    reg.add_argument("--source", choices=("recorded", "synthetic"), required=True)
    reg.add_argument("--split", choices=SPLITS, default="development")
    reg.add_argument("--surface", default="unknown")
    reg.add_argument("--notes", default="")
    inspect = sub.add_parser("inspect")
    inspect.add_argument("clip")
    inspect.add_argument("--every", type=int)
    run = sub.add_parser("evaluate")
    run.add_argument("clip")
    still = sub.add_parser("photos")
    still.add_argument("folder", nargs="?", type=Path, default=Path("data/real"))
    args = parser.parse_args()
    if args.action == "register":
        result = register(args.path, args.clip, args.flight, source=args.source, split=args.split,
                          surface=args.surface, notes=args.notes)
    elif args.action == "photos":
        result = dict(images=len(photos(args.folder, next_output("stills"))))
    else:
        record = load(args.clip)
        if args.action == "inspect":
            result = inspect_video(Path(record["path"]),
                                   next_output(args.clip+"_frames") if args.every is not None else None,
                                   args.every if args.every is not None else 1)
        else:
            result = evaluate(record, next_output(args.clip))
    print(json.dumps(result, indent=2))


def next_output(name: str) -> Path:
    """Preserve previous runs and partial output if an encoder failed."""
    path = OUTPUT / name
    index = 1
    while path.exists():
        index += 1
        path = OUTPUT / f"{name}_{index}"
    print(path)
    return path


if __name__ == "__main__":
    main()
