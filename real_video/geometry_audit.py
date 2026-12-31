"""R.10 post-hoc inspection of recoveries, kept out of fixed cohorts."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from real_video.adaptation_review import ROOT, read
from real_video.evaluation_metrics import measure
from real_video.geometry_report import tile
from real_video.geometry_review import convert
from real_video.geometry_replay import METHODS
from real_video.neural_report import checked, save


def inspect(folder: Path, drafts: Path, out: Path):
    base = ROOT/"n_inputs"
    records = json.loads(drafts.read_bytes())
    indices = {(r["clip"], r["frame"]): r for r in records}
    if len(indices) != len(records):
        raise ValueError("Duplicate draft")
    existing = {(r["clip"], int(r["frame"])) for r in read(out/"scores.csv")}
    samples, tiles, used = [], [], set()
    for entry in json.loads((base/"clips.json").read_bytes()):
        name = entry["clip"]
        matches = [k for k in indices if k[0] == name]
        if not matches:
            continue
        source = base/name
        logs = list(map(json.loads, checked(source/"frames.jsonl", entry["log_hash"]).read_bytes().splitlines()))
        rgb = np.load(checked(source/"rgb.npy", entry["rgb_hash"]), mmap_mode="r")
        rows = list(map(json.loads, (folder/(name+".jsonl")).read_bytes().splitlines()))
        for key in matches:
            i = key[1]
            if i <= 0 or i >= len(rows) or key in existing or rows[i]["reason"] != "supported":
                raise ValueError("Expected a new mid-clip recovery")
            label = convert(indices[key], entry, logs[i])
            used.add(key)
            tiles.append(tile(rgb[i], rows[i], label, (entry["width"], entry["height"]), name))
            for method in METHODS:
                result = measure(rows[i][method], label, "edges", entry)
                samples.append(dict(clip=name, model=method, **result))
    if used != set(indices):
        raise ValueError("Unknown clip")
    save(out/"targeted.csv", samples)
    if not cv2.imwrite(str(out/"targeted.jpg"), np.vstack(tiles)):
        raise OSError("Image export failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "drafts", "out"):
        parser.add_argument(name, type=Path)
    inspect(**vars(parser.parse_args()))
