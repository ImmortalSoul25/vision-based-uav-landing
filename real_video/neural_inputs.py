"""N.2–5. Native classical replay and frame-indexed RGB inputs, no labels in inference."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from perception.surface_detector import SurfaceDetector
from real_video.dataset import digest, identifier
from real_video.video_reader import VideoReader
from real_video.visualizer import analyze

ROOT = Path("data/real")
SNAPSHOT = Path("results/ml/intake_j_roads")


def resize(rgb):
    """Same pixel-centre conventions, padding colour and interpolation as M.3."""
    factor = min(320/rgb.width, 180/rgb.height)
    w, h = [max(1, round(d*factor)) for d in rgb.size]
    left, top = (320-w)//2, (180-h)//2
    dest = Image.new("RGB", (320, 180), (124, 116, 104))
    dest.paste(rgb.resize((w, h), Image.Resampling.BILINEAR), (left, top))
    return np.asarray(dest), (left, top, w, h)


def geometry(info, lines):
    row = dict(mode=info["mode"], geometry_status=info["geometry_status"])
    if info["mode"] == "GEOMETRY_ONLY":
        for side in ("left", "right"):
            for key in ("a", "b", "y_min", "y_max"):
                row[f"{side}_{key}"] = float(lines[side][key])
    return row


def prepare_clip(job):
    root, folder, entry = job
    cv2.setNumThreads(1)
    path = root/entry["path"]
    if digest(path) != entry["sha256"]:
        raise ValueError(f"Changed recording {path}")
    out = folder/identifier(entry["clip"])
    out.mkdir()
    detector = SurfaceDetector()
    dest = out/"rgb.npy"
    cache = np.lib.format.open_memmap(dest, mode="w+", dtype=np.uint8,
                                      shape=(entry["frames"], 180, 320, 3))
    with VideoReader(path) as reader, (out/"frames.jsonl").open("w") as stream:
        if abs(entry["fps"]-reader.fps) > .001:
            raise ValueError("FPS differs from intake")
        for frame in reader:
            image = frame.image
            if frame.index >= len(cache):
                raise ValueError("More frames than intake")
            start = perf_counter()
            rgb = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            small, box = resize(rgb)
            ready = perf_counter()
            cache[frame.index] = small
            a = perf_counter()
            old, _, lines = analyze(image)
            b = perf_counter()
            current, surface = detector.process(image, frame.seconds)
            c = perf_counter()
            row = dict(frame=frame.index, timestamp_s=frame.seconds, clock=frame.clock,
                       resize_ms=1000*(ready-start), baseline_ms=1000*(b-a), surface_ms=1000*(c-b),
                       baseline=geometry(old, lines), surface=geometry(current, surface))
            print(json.dumps(row, allow_nan=False), file=stream)
    if (frame.index+1 != len(cache) or abs(entry["last_timestamp"]-frame.seconds) > 1e-5
            or digest(path) != entry["sha256"]):
        raise ValueError(f"Incomplete or changed source {path}")
    cache.flush()
    del cache
    print(entry["clip"], entry["frames"], flush=True)
    return dict(entry, width=rgb.width, height=rgb.height, box=box, rgb_hash=digest(dest),
                log_hash=digest(out/"frames.jsonl"))


def prepare(out, root=ROOT, snapshot=SNAPSHOT, workers=3):
    sources = json.loads((snapshot/"registry.json").read_bytes())["videos"]
    if not sources or len({v["clip"] for v in sources}) != len(sources) or workers < 1:
        raise ValueError("Expected unique clips and positive workers")
    out.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("OPENCV_FFMPEG_THREADS", "1")
    with ProcessPoolExecutor(workers) as pool:
        entries = list(pool.map(prepare_clip, [(root, out, r) for r in sources]))
    (out/"clips.json").write_text(json.dumps(entries, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    prepare(**vars(parser.parse_args()))
