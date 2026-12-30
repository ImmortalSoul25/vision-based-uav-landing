"""Independent 13.2J readback. Run after a completed preparation snapshot."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import cv2
import numpy as np

from real_video.dataset import digest
from real_video.segmentation import CLASSES


def verify_row(folder: Path, row: dict) -> None:
    """Require pixel-exact class mapping, original sizes and complete artifacts."""
    name = f"{row['id']:06d}"

    def require(condition, reason):
        if not condition:
            raise ValueError(f"Record {name}: {reason}")

    def load(key, sub, suffix):
        filename = f"{sub}/{name}.{suffix}"
        require(row.get(key) == filename, f"unexpected {key} path")
        image = cv2.imread(str(folder/filename), cv2.IMREAD_UNCHANGED)
        require(image is not None and image.dtype == np.uint8, f"unreadable {key}")
        return image

    require(row["training_ready"] is False, "unexpected training release")
    if row["dataset"].startswith("roads_"):
        if "classes" in row or "binary" in row:
            require(row.get("role") == "road_reviewed" and row["status"] == "reviewed"
                    and row.get("annotation"), "road mask without reviewed annotation")
    if row["status"] in ("missing", "invalid"):
        require("classes" not in row, "mask on invalid record")
        return
    shape = row["height"], row["width"]
    preview = load("preview", "preview", "jpg")
    require(preview.ndim == 3 and preview.shape[1] == 512, "invalid preview")
    if row["dataset"] == "videos":
        require(load("extracted", "frames", "png").shape == (*shape, 3), "frame mismatch")
    if row["status"] in ("quarantined", "unlabeled"):
        require("classes" not in row and "binary" not in row, "unexpected labels")
        return
    require(row["status"] in ("imported", "draft", "reviewed"), "unknown status")
    mask = load("classes", "classes", "png")
    binary = load("binary", "binary", "png")
    require(mask.shape == shape and binary.shape == shape, "mask dimensions")
    require(digest(folder/row["classes"]) == row["mask_sha256"], "mask checksum")
    counts = np.bincount(mask.ravel(), minlength=256)
    require(set(np.flatnonzero(counts)).issubset(CLASSES), "unknown pixel ID")
    require({str(k): int(counts[k]) for k in CLASSES} == row["pixels"], "pixel histogram")
    if row.get("role") == "pavement_distractor":
        require(not counts[1], "target pixels on a road negative")
    expected = np.where(mask == 255, 255, mask == 1)
    require(np.array_equal(binary, expected), "binary conversion")


def verify(folder: Path) -> dict:
    registry = json.loads((folder/"registry.json").read_text(encoding="utf-8"))
    with (folder/"samples.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if registry["rows"] != len(rows) or any(i != r["id"] for i, r in enumerate(rows)):
        raise ValueError("Incomplete or reordered manifest")
    with ThreadPoolExecutor(4) as pool:
        for _ in pool.map(lambda r: verify_row(folder, r), rows):
            pass
    counts = {}
    for key, sub in [("classes", "classes"), ("binary", "binary"), ("extracted", "frames"),
                     ("preview", "preview")]:
        expected = {r[key] for r in rows if key in r}
        actual = {p.relative_to(folder).as_posix() for p in (folder/sub).iterdir()}
        if expected != actual:
            raise ValueError(f"Unlisted or missing {sub} artifacts")
        counts[sub] = len(actual)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(verify(parser.parse_args().folder))
