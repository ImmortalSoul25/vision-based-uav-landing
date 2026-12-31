"""O.1–3 and O.10. Local review queue and development diagnostics."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from real_video.neural_report import checked, pixels, prediction, save

ROOT = Path("results/ml")


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def draft(ref):
    """Native network coordinates. Ignore a two-pixel boundary and occlusions."""
    mask = np.zeros((180, 320), np.uint8)
    for key, value in (("polygon", 1), ("ignore", 255)):
        if not ref[key] and key == "ignore":
            continue
        pts = np.asarray(ref[key])
        if (pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3 or not np.issubdtype(pts.dtype, np.integer)
                or (pts < 0).any() or (pts >= [320, 180]).any()):
            raise ValueError("Invalid draft vertices")
        cv2.fillPoly(mask, [pts.astype(np.int32)], value)
        if key == "polygon":
            cv2.polylines(mask, [pts.astype(np.int32)], True, 255, 3)
    if not (mask == 1).any():
        raise ValueError("No visible target")
    return mask


def select(rows):
    """One frame per time decile, rotating diagnostic priorities."""
    if len(rows) < 10:
        raise ValueError("Need ten frames")
    for j, part in enumerate(np.array_split(np.arange(len(rows)), 10)):
        key, score = [
            ("classical_only", lambda r: int(r["surface"])-int(r["proxy"])),
            ("motion", lambda r: float(r.get("change_fraction") or 0)),
            ("extent", lambda r: float(r["area"])),
            ("neural_only", lambda r: int(r["proxy"])-int(r["surface"])),
            ("time", lambda r: 0)][j % 5]
        yield int(max(part, key=lambda i: (score(rows[i]), -abs(i-part.mean())))), key


def blend(rgb, mask):
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    bgr[mask == 1] = bgr[mask == 1]*.5 + np.array([0, 127, 0])
    bgr[mask == 255] = bgr[mask == 255]*.5 + np.array([120, 0, 120])
    return bgr


def review(root, compare=False):
    inputs = ROOT/"n_inputs"
    entries = json.loads((inputs/"clips.json").read_bytes())
    refs = json.loads((ROOT/"o_refs.json").read_bytes())
    queue, samples, sheet, findings = [], [], [], []
    out = root/("comparison" if compare else "selection")
    out.mkdir()
    models = {"baseline": (ROOT/"n_predictions", ROOT/"n_final")}
    if compare:
        for name in ("transfer", "mixed"):
            models[name] = (root/(name+"_pred"), root/(name+"_report"))
    for e in entries:
        clip = e["clip"]
        rgb = np.load(checked(inputs/clip/"rgb.npy", e["rgb_hash"]), mmap_mode="r")
        ref = refs[clip]
        i = ref["frame"]
        if ref["sha256"] != e["sha256"] or not 0 <= i < len(rgb):
            raise ValueError("Draft identity mismatch")
        truth = draft(ref)
        tiles = [blend(rgb[i], truth)]
        if not compare:
            cv2.imwrite(str(out/(clip+".png")), truth)
            rows = read(ROOT/"n_final"/(clip+".csv"))
            if len(rows) != len(rgb) or any(int(r["frame"]) != k for k, r in enumerate(rows)):
                raise ValueError("Inconsistent frame order")
            for k, reason in select(rows):
                file = f"{clip}_{k:05}.png"
                if not cv2.imwrite(str(out/file), cv2.cvtColor(rgb[k], cv2.COLOR_RGB2BGR)):
                    raise OSError(file)
                queue.append(dict(clip=clip, frame=k, timestamp=rows[k]["timestamp_s"],
                                  sha256=e["sha256"], file=file, priority=reason, status="unreviewed"))
        for name, (folder, report) in models.items():
            info = json.loads((folder/"inference.json").read_bytes())
            checked(inputs/"clips.json", info["inputs"])
            p = prediction(folder/(clip+".npy"), info["predictions"][clip], rgb.shape[:3])[i]
            samples.append(dict(clip=clip, frame=i, model=name, **pixels(p > .5, truth)))
            if compare:
                tiles.append(blend(rgb[i], p > .5))
        sheet.append(np.hstack(tiles))
    cv2.imwrite(str(out/"sheet.jpg"), np.vstack(sheet))
    if queue:
        save(out/"queue.csv", queue)
    save(out/"drafts.csv", samples)
    # Edge ambiguity may depend on predicted support. Compare identical frames.
    def key(r):
        return r["clip"], r["frame"]

    excluded = {key(r) for _, report in models.values() for r in read(report/"edges.csv")
                if r["result"] == "skip" or r["visibility"] == "absent"}
    for name, (folder, report) in models.items():
        summary = json.loads((report/"summary.json").read_bytes())
        if summary["checkpoint"] != json.loads((folder/"inference.json").read_bytes())["checkpoint"]:
            raise ValueError("Mismatched report")
        edges = [r for r in read(report/"edges.csv") if r["model"] == "proxy"
                 and key(r) not in excluded]
        if not edges or {key(r) for r in edges} != {key(r) for r in read(ROOT/"n_final/edges.csv") if key(r) not in excluded}:
            raise ValueError("Reference cohort changed")
        scores = [r for r in samples if r["model"] == name]
        groups = summary["pixels"]
        classical = sum(r["model"] == "surface" and key(r) not in excluded and r["result"] == "match"
                        for r in read(report/"edges.csv"))
        findings.append(dict(model=name, common=len(edges), classical=classical, **{k: sum(r["result"] == k for r in edges)
                             for k in ("match", "miss", "too_narrow", "disjoint", "misaligned")},
                             polygons=groups["visual_draft_480"]["micro_iou"],
                             road_recall=groups["reviewed_roads"]["recall"],
                             aircraft_fp=groups["draft"]["aircraft_fp"],
                             absent_fp=groups["visual_absence_draft"]["false_positive_frames"],
                             absent_pixels=groups["visual_absence_draft"]["fp"],
                             toggles=summary["toggle"], new_mean_iou=np.mean([r["iou"] for r in scores])))
    save(out/"results.csv", findings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--compare", action="store_true")
    review(**vars(parser.parse_args()))
