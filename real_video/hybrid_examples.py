"""Extract the two annotated advisory fallback failures from Q replay."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from real_video.adaptation_review import ROOT, read
from real_video.neural_report import references


def extract(out: Path):
    extra = json.loads((ROOT/"n_drafts.json").read_bytes())
    inputs = ROOT/"n_inputs"
    entries = json.loads((inputs/"clips.json").read_bytes())
    scores = {(s["clip"], int(s["frame"]), s["model"]): s for s in read(out/"scores.csv")}
    tiles = []
    for (name, index, method), row in scores.items():
        if method != "advisory" or row["available"] != "True" or row["result"] != "misaligned":
            continue
        if scores[name, index, "classical"]["result"] != "miss":
            continue
        entry = next(e for e in entries if e["clip"] == name)
        logs = list(map(json.loads, (inputs/name/"frames.jsonl").read_bytes().splitlines()))
        label = references(entry, extra, logs)[index]
        cap = cv2.VideoCapture(str(out/(name+".mp4")))
        try:
            for _ in range(index+1):
                ok, tile = cap.read()
                if not ok:
                    raise ValueError("Incomplete review")
        finally:
            cap.release()
        for key in ("left", "right"):
            pts = np.array(label[key])
            points = np.rint((pts+.5)*[320/entry["width"], 180/entry["height"]]-.5).astype(np.int32)
            for x in (0, 640):
                cv2.polylines(tile, [points+[x, 24]], False, (255, 0, 255), 2)
        tiles.append(tile)
    if tiles and not cv2.imwrite(str(out/"fallback.jpg"), np.vstack(tiles)):
        raise OSError("Failed to save fallback sheet")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    extract(**vars(parser.parse_args()))
