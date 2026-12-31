"""R.1–R.5. Source-bound draft queue, separate from Q labels and training."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from real_video.adaptation_review import ROOT, read
from real_video.neural_report import checked, references, save


def select(n, occupied):
    """Two time strata without using model predictions."""
    result = []
    for fraction in (.20, .60):
        remaining = set(range(n))-set(occupied)-set(result)
        if not remaining:
            raise ValueError("Insufficient distinct frames")
        result.append(min(remaining, key=lambda i: (abs(i-fraction*(n-1)), i)))
    return result


def convert(record, entry, log):
    """Validate editable 320x180 edge strokes, map pixel centres to native video."""
    if (record["sha256"] != entry["sha256"] or record["clip"] != entry["clip"]
            or record["frame"] != log["frame"] or record["clock"] != log["clock"]
            or record["timestamp_s"] != log["timestamp_s"]):
        raise ValueError("Mismatched draft identity")
    if record["visibility"] in ("uncertain", "absent"):
        if record["left"] or record["right"]:
            raise ValueError("Unexpected strokes")
        return record
    if record["visibility"] not in ("partial", "full"):
        raise ValueError("Unknown visibility")
    native = dict(record)
    edges = []
    for side in ("left", "right"):
        p = np.asarray(record[side], dtype=float)
        if (p.ndim != 2 or p.shape[1] != 2 or len(p) < 2 or not np.isfinite(p).all()
                or (p < 0).any() or (p > [319, 179]).any() or (np.diff(p[:, 1]) <= 0).any()):
            raise ValueError("Use increasing visible edge rows")
        edges.append(p)
        native[side] = ((p+.5)*[entry["width"]/320, entry["height"]/180]-.5).tolist()
    y = np.arange(max(p[0, 1] for p in edges), min(p[-1, 1] for p in edges)+1)
    if len(y) < 2:
        raise ValueError("No common rows")
    l, r = [np.interp(y, p[:, 1], p[:, 0]) for p in edges]
    if (l >= r).any():
        raise ValueError("Crossed labels")
    native["center_320"] = np.column_stack(((l+r)/2, y)).tolist()
    return native


def prepare(out: Path):
    base = ROOT/"n_inputs"
    entries = json.loads((base/"clips.json").read_bytes())
    extra = json.loads((ROOT/"n_drafts.json").read_bytes())
    masks = json.loads((ROOT/"o_refs.json").read_bytes())
    out.mkdir(parents=True)
    queue, tiles, audit = [], [], []
    scores = read(ROOT/"q_final/scores.csv")
    for e in entries:
        name = e["clip"]
        path = base/name
        rgb = np.load(checked(path/"rgb.npy", e["rgb_hash"]), mmap_mode="r")
        logs = list(map(json.loads, checked(path/"frames.jsonl", e["log_hash"]).read_bytes().splitlines()))
        labels = references(e, extra, logs)
        for s in scores:
            if s["model"] != "classical" or s["clip"] != name or s["result"] not in ("miss", "misaligned"):
                continue
            i = int(s["frame"])
            if (name, i) in (("atheletictrack_01", 34), ("atheletictrack_01", 38)):
                continue
            audit.append(dict(clip=name, frame=i, surface=e["surface"], visibility=s["visibility"],
                              result=s["result"], reason=logs[i]["surface"]["geometry_status"],
                              left=s["left_fraction"], right=s["right_fraction"], center_pct=s["center_pct_image"]))
        for i in select(len(rgb), set(labels) | {masks[name]["frame"]}):
            log = logs[i]
            queue.append(dict(clip=name, sha256=e["sha256"], frame=i, timestamp_s=log["timestamp_s"],
                              clock=log["clock"], visibility="uncertain", provenance="r_visual_draft_320",
                              left=[], right=[]))
            image = cv2.cvtColor(rgb[i], cv2.COLOR_RGB2BGR)
            tile = cv2.copyMakeBorder(image, 18, 0, 0, 0, cv2.BORDER_CONSTANT)
            cv2.putText(tile, f"{len(queue)} {name} #{i}", (4, 13), 0, .4, (255, 255, 255), 1)
            tiles.append(tile)
    save(out/"failures.csv", audit)
    (out/"queue.json").write_text(json.dumps(queue, indent=2))
    for k in range(0, len(tiles), 10):
        page = np.vstack([np.hstack(tiles[i:i+2]) for i in range(k, min(k+10, len(tiles)), 2)])
        if not cv2.imwrite(str(out/f"source_{k}.png"), page):
            raise OSError("Preview failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    prepare(**vars(parser.parse_args()))
