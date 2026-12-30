"""Compare unlabelled appearance statistics at common resolution. No model inference."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import cv2
import numpy as np

from real_video.dataset_review import save_csv
from simulation.synthetic_sequences import verify_sequences
from simulation.synthetic_world import LAYOUTS


def sequence_preview(folder: Path, rows: list, count: int) -> None:
    """Write a real-time 6 s preview of the first take of each layout."""
    if count < 2:
        raise ValueError("Need at least two frames")
    first = {}
    for row in rows:
        first.setdefault(row["dataset"], row["sequence"])
    chosen = [r for r in rows if first[r["dataset"]] == r["sequence"]]
    height, width = cv2.imread(str(folder/chosen[0]["preview"])).shape[:2]
    path = folder/"approaches.avi"
    video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"),
                            (count-1)/6, (width, height+height%2+26))
    if not video.isOpened():
        raise OSError("Cannot open MJPG preview writer")
    try:
        for row in chosen:
            tile = cv2.imread(str(folder/row["preview"]))
            tile = cv2.copyMakeBorder(tile, 26, height%2, 0, 0, cv2.BORDER_CONSTANT)
            pose = row["pose"]
            text = (f"{row['dataset']}   {row['time_s']:.1f}s    "
                    f"distance {pose['distance_m']:.1f}m    height {pose['altitude_m']:.1f}m")
            cv2.putText(tile, text, (7, 18), 0, .49, (245, 245, 245), 1, cv2.LINE_AA)
            video.write(tile)
    finally:
        video.release()
    capture = cv2.VideoCapture(str(path))
    try:
        if not all(capture.read()[0] for _ in chosen) or capture.read()[0]:
            raise ValueError("Incomplete preview")
    finally:
        capture.release()


def features(image: np.ndarray) -> dict:
    """Measure intensity, contrast, chroma and edge density on identical pixel grids."""
    small = cv2.resize(image, (320, 180), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    sat = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[:, :, 1]
    return dict(brightness=float(gray.mean()), contrast=float(gray.std()),
                saturation=float(sat.mean()), edge_pct=float((cv2.Canny(gray, 60, 140)>0).mean()*100))


def samples(folder: Path):
    return list(map(json.loads, (folder/"samples.jsonl").read_bytes().splitlines()))


def summarize(rows: list) -> dict:
    if not rows:
        raise ValueError("No observations")
    return {key: np.round(np.percentile([r[key] for r in rows], [10, 50, 90]), 3).tolist()
            for key in ("brightness", "contrast", "saturation", "edge_pct")}


def audit(folder: Path, real: Path, baseline: Path | None = None):
    verify_sequences(folder)
    synthetic = samples(folder)
    observations = []
    by_source = defaultdict(list)
    for name, root in (("real", real), ("pilot", baseline), ("synthetic", folder)):
        if root is None:
            continue
        for row in samples(root):
            if name == "real" and row["dataset"] != "videos":
                continue
            path = row["extracted"] if name == "real" else row["source"]
            image = cv2.imread(str(root/path))
            if image is None:
                raise ValueError(f"Missing image {path}")
            item = dict(source=name, file=path, family=row.get("clip", row["family"]),
                        **features(image))
            observations.append(item)
            by_source[name].append(item)
    if not by_source["real"]:
        raise ValueError("Expected extracted real frames")
    report = dict(percentiles=[10, 50, 90], sizes={k: len(v) for k, v in by_source.items()},
                  metrics={k: summarize(v) for k, v in by_source.items()},
                  real_clips=len({r["family"] for r in by_source["real"]}),
                  layouts=Counter(r["dataset"] for r in synthetic),
                  flags=Counter(f for r in synthetic for f in r["flags"]),
                  scales=Counter(r["scale"] for r in synthetic),
                  unique_images=len({r["sha256"] for r in synthetic}),
                  touching=sum(r.get("touches_border", False) for r in synthetic),
                  all_ignore=sum(r["pixels"]["255"] == r["width"]*r["height"] for r in synthetic))
    save_csv(folder/"appearance.csv", observations, list(observations[0]))
    (folder/"audit.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    tiles = []
    for kind in LAYOUTS:
        candidates = [r for r in synthetic if r["dataset"] == kind]
        if candidates:
            row = candidates[int(.75*len(candidates)):]
            chosen = max(row, key=lambda r: r["pixels"]["1"]+r["pixels"]["2"])
            tile = cv2.imread(str(folder/chosen["preview"]))
            cv2.putText(tile, kind, (6, 18), 0, .5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(tile, kind, (6, 18), 0, .5, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(tile)
    if not cv2.imwrite(str(folder/"examples.jpg"), np.vstack(tiles)):
        raise OSError("Failed to write sheet")
    sequence_preview(folder, synthetic, sum(r["sequence"] == synthetic[0]["sequence"] for r in synthetic))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--real", type=Path, default=Path("results/ml/intake_j_roads"))
    parser.add_argument("--baseline", type=Path)
    cv2.setNumThreads(1)
    print(json.dumps(audit(**vars(parser.parse_args()))))
