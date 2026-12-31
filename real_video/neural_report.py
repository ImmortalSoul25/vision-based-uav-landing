"""13.2N. Offline diagnostics only. No tracking, guidance or pose outputs."""
import argparse
import csv
from itertools import groupby
import json
from pathlib import Path

import cv2
import numpy as np

from real_video.annotations import Annotations
from real_video.dataset import digest
from real_video.evaluation_metrics import measure
from real_video.neural_inputs import ROOT, resize
from real_video.segmentation import Frame, Label, frames, ROOT as MASKS
from PIL import Image


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Changed input {path}")
    return path


def save(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def proxy(mask: np.ndarray, width: int, height: int) -> dict:
    """Diagnostic line fit on longest contiguous run with two unclipped sides."""
    lost = dict(mode="LOST")
    if not mask.any():
        return lost
    _, ids, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    component = ids == 1+stats[1:, cv2.CC_STAT_AREA].argmax()
    left = component.argmax(1)
    right = mask.shape[1]-1-component[:, ::-1].argmax(1)
    valid = ((left > 0) & (right < mask.shape[1]-1) & (right-left >= 2)
             & (component.sum(1) == right-left+1))
    rows = np.flatnonzero(valid)
    run = max(np.split(rows, np.where(np.diff(rows) > 1)[0]+1), key=len)
    if len(run) < 5:
        return lost
    y = (run+.5)*height/mask.shape[0]-.5
    out = dict(mode="GEOMETRY_ONLY")
    ends = []
    for side, x in (("left", left), ("right", right)):
        a, b = np.polyfit(y, (x[run]+.5)*width/mask.shape[1]-.5, 1)
        ends.append(a*y[[0, -1]]+b)
        for key, value in zip(("a", "b", "y_min", "y_max"), (a, b, y[0], y[-1])):
            out[side+"_"+key] = value
    return out if np.all(ends[1] > ends[0]) else lost


def pixels(mask, truth):
    """Class 255 has no vote, including outside partial positive labels."""
    tp = int((mask & (truth == 1)).sum())
    fp = int((mask & (truth != 1) & (truth != 255)).sum())
    positives = int((truth == 1).sum())
    negatives = int(((truth != 1) & (truth != 255)).sum())
    return dict(tp=tp, fp=fp, positives=positives, negatives=negatives,
                aircraft_fp=int((mask & (truth == 3)).sum()), aircraft=int((truth == 3).sum()),
                recall=tp/positives if positives else None,
                iou=tp/(positives+fp) if negatives and positives+fp else None)


def prediction(path, sha, shape):
    arr = np.load(checked(path, sha), mmap_mode="r")
    if arr.shape != shape or arr.dtype != np.float32 or not (0 <= arr.min() and arr.max() <= 1):
        raise ValueError("Invalid probability map")
    return arr


def road_scores(folder, stills, threshold=.5):
    rows = []
    for item in stills:
        frame = next(frames(checked(ROOT/item["source"], item["sha256"])))
        label = Label(item["sha256"], frame)
        checked(label.path, item["label_sha"])
        truth = label.verify(label.doc)
        p = prediction(folder/f"still_{item['id']}.npy", item["prediction"], (180, 320))
        _, (x, y, w, h) = resize(Image.fromarray(frame.image))
        mask = native(p[y:y+h, x:x+w] > threshold, truth.shape[::-1])
        rows.append(dict(id=item["id"], **pixels(mask, truth)))
    return rows


def native(mask, size):
    return cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST_EXACT).astype(bool)


def references(entry, extra, logs):
    name = entry["clip"]
    record = dict(entry, video=dict(entry, last_timestamp_s=entry["last_timestamp"]))
    labels = Annotations(record, "whole_track" if "track" in name else "runway").labels
    if name in extra:
        doc = extra[name]
        if doc["sha256"] != entry["sha256"] or (entry["width"], entry["height"]) != (1280, 720):
            raise ValueError("Extra draft mismatch")
        for label in doc["labels"]:
            i = label["frame"]
            if i in labels:
                raise ValueError("Duplicate reference")
            labels[i] = label
    for i, label in labels.items():
        if (not 0 <= i < len(logs) or label["clock"] != logs[i]["clock"]
                or abs(label["timestamp_s"]-logs[i]["timestamp_s"]) > 1e-6):
            raise ValueError(f"Misaligned reference {name} {i}")
    return labels


def draw(rgb, p, log, size, name, label, threshold=.5):
    """Fixed probability scale and raw threshold overlay. White marks draft boundaries."""
    source = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    lines = source.copy()
    overlay = source.copy()
    overlay[p > threshold] = overlay[p > threshold]*.45 + np.array([0, 140, 0])
    scale = np.array([320, 180])/size
    for side in ("left", "right"):
        for model, colour in (("baseline", (0, 180, 255)), ("surface", (255, 255, 0))):
            row = log[model]
            if row["mode"] == "GEOMETRY_ONLY":
                y = np.array([row[side+"_y_min"], row[side+"_y_max"]])
                xy = np.column_stack((row[side+"_a"]*y+row[side+"_b"], y))
                cv2.line(lines, *np.rint((xy+.5)*scale-.5).astype(int), colour, 2)
        if label and label.get(side):
            pts = np.rint((np.array(label[side])+.5)*scale-.5).astype(np.int32)
            cv2.polylines(overlay, [pts], False, (255, 255, 255), 1)
    heat = cv2.applyColorMap(np.rint(p*255).astype(np.uint8), cv2.COLORMAP_TURBO)
    tiles = []
    for im, title in zip((source, lines, heat, overlay),
                         (f"{name} #{log['frame']} {log['timestamp_s']:.2f}s",
                          "Orange 13.1 / cyan 13.2", "Target score 0 blue to 1 red",
                          f"Green > {threshold:g} / white draft")):
        tile = cv2.copyMakeBorder(im, 22, 0, 0, 0, cv2.BORDER_CONSTANT)
        cv2.putText(tile, title, (5, 16), 0, .43, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    return np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])


def temporal(mask, previous):
    if previous is None:
        return {}
    union = (mask | previous).sum()
    return dict(temporal_iou=(mask & previous).sum()/union if union else None,
                change_fraction=(mask ^ previous).mean(),
                toggle=int(mask.any() != previous.any()))


def longest_empty(rows):
    return max((len(list(group)) for present, group in groupby(rows, lambda r: r["area"] > 0)
                if not present), default=0)


def evaluate(entry, inputs, predictions, sha, extra, out, scores, masks, reviews, threshold=.5):
    name, n = entry["clip"], entry["frames"]
    size = entry["width"], entry["height"]
    checked(ROOT/entry["path"], entry["sha256"])
    folder = inputs/name
    logs = [json.loads(s) for s in checked(folder/"frames.jsonl", entry["log_hash"]).read_bytes().splitlines()]
    rgb = np.load(checked(folder/"rgb.npy", entry["rgb_hash"]), mmap_mode="r")
    if (len(logs) != n or rgb.shape != (n, 180, 320, 3) or entry["box"] != [0, 0, 320, 180]
            or any(r["frame"] != i or (i and r["timestamp_s"] <= logs[i-1]["timestamp_s"])
                   for i, r in enumerate(logs))):
        raise ValueError("Invalid video sequence or unsupported padding")
    maps = prediction(predictions/(name+".npy"), sha, (n, 180, 320))
    labels = references(entry, extra, logs)
    indices = {int(f.stem) for f in (MASKS/entry["sha256"][:16]).glob("*.json")}
    path = out/(name+".mp4")
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), entry["fps"], (640, 404))
    if not writer.isOpened():
        raise OSError(path)
    previous = None
    rows = []
    try:
        for i, (p, log) in enumerate(zip(maps, logs)):
            mask = p > threshold
            label = labels.get(i)
            t = log["timestamp_s"]
            row = dict(frame=i, timestamp_s=t, area=mask.mean(), peak=p.max(),
                       **temporal(mask, previous))
            previous = mask
            for model, geometry in (("baseline", log["baseline"]), ("surface", log["surface"]),
                                    ("proxy", proxy(mask, *size))):
                row[model] = int(geometry["mode"] == "GEOMETRY_ONLY")
                if label:
                    score = measure(geometry, label, "edges", entry)
                    scores.append(dict(clip=name, model=model, **score))
                    row[model+"_result"] = score["result"]
            if label and (label.get("polygon") or label["visibility"] == "absent"):
                truth = np.zeros(size[::-1], np.uint8)
                if label.get("polygon"):
                    cv2.fillPoly(truth, [np.array(label["polygon"], np.int32)], 1)
                masks.append(dict(clip=name, frame=i, source=label["provenance"],
                                  **pixels(native(mask, size), truth)))
            if i in indices:
                frame = Frame(i, t, log["clock"], np.empty((*size[::-1], 3), np.uint8))
                ref = Label(entry["sha256"], frame)
                truth = ref.verify(ref.doc)
                if name == "road_01" and i == 0:
                    row["excluded"] = "superseded road policy"
                else:
                    masks.append(dict(clip=name, frame=i, source=ref.doc["status"],
                                      **pixels(native(mask, size), truth)))
            rows.append(row)
            writer.write(draw(rgb[i], p, log, size, name, label, threshold))
    finally:
        writer.release()
    reader = cv2.VideoCapture(str(path))
    count = 0
    while reader.read()[0]:
        count += 1
    reader.release()
    if count != n:
        raise ValueError("Incomplete review video")
    save(out/(name+".csv"), rows)
    chosen = []
    for reason, key in [
        ("edge_check", lambda r: (r.get("proxy_result") in {"misaligned", "too_narrow",
                                                          "miss", "disjoint", "false_alarm"},
                                  r.get("surface_result") == "match", r["surface"] != r["proxy"])),
        ("largest_change", lambda r: r.get("change_fraction", 0)),
        ("largest_mask", lambda r: r["area"])]:
        options = [r for r in rows if all(abs(r["timestamp_s"]-s) >= .75 for s in chosen)]
        if not options:
            break
        r = max(options, key=key)
        chosen.append(r["timestamp_s"])
        i = r["frame"]
        tile = draw(rgb[i], maps[i], logs[i], size, name, labels.get(i), threshold)
        file = f"{name}_{i:04}_{reason}.png"
        if not cv2.imwrite(str(out/file), tile):
            raise OSError(file)
        reviews.append(dict(clip=name, reason=reason, file=file, **r))
    summary = dict(clip=name, frames=n, nonempty=sum(r["area"] > 0 for r in rows),
                   substantial=sum(r["area"] >= .01 for r in rows),
                   longest_empty_frames=longest_empty(rows), mean_area=np.mean([r["area"] for r in rows]),
                   p95_change=np.percentile([r["change_fraction"] for r in rows[1:]], 95))
    for key in ("baseline", "surface", "proxy", "toggle"):
        summary[key] = sum(r.get(key, 0) for r in rows)
    for key in ("resize_ms", "baseline_ms", "surface_ms"):
        summary[key] = np.median([r[key] for r in logs])
    print(name, n, flush=True)
    return summary


def aggregate(clips, scores, masks, roads):
    """Keep sources separate. Empty or ignored denominators remain undefined."""
    result = {k: sum(int(c[k]) for c in clips) for k in
              ("frames", "nonempty", "substantial", "baseline", "surface", "proxy", "toggle")}
    edges = {}
    for row in scores:
        group = edges.setdefault(row["provenance"], {}).setdefault(row["model"], {})
        key = row["result"]
        group[key] = group.get(key, 0)+1
    result["edges"] = edges
    result["pixels"] = {}
    for source in sorted({r["source"] for r in masks} | {"reviewed_roads"}):
        rows = roads if source == "reviewed_roads" else [r for r in masks if r["source"] == source]
        totals = {k: sum(int(r[k]) for r in rows) for k in
                  ("tp", "fp", "positives", "negatives", "aircraft_fp", "aircraft")}
        pos = totals["positives"]
        totals.update(samples=len(rows), recall=totals["tp"]/pos if pos else None,
                      zero_overlap=sum(int(r["positives"]) > 0 and int(r["tp"]) == 0 for r in rows),
                      false_positive_frames=sum(int(r["fp"]) > 0 for r in rows),
                      micro_iou=totals["tp"]/(pos+totals["fp"]) if pos and totals["negatives"] else None)
        result["pixels"][source] = totals
    return result


def report(inputs: Path, predictions: Path, out: Path, drafts: Path, threshold=.5):
    if not 0 < threshold < 1:
        raise ValueError("Invalid probability threshold")
    cv2.setNumThreads(1)
    info = json.loads((predictions/"inference.json").read_bytes())
    entries = json.loads(checked(inputs/"clips.json", info["inputs"]).read_bytes())
    extra = json.loads(drafts.read_bytes())
    out.mkdir(parents=True, exist_ok=False)
    scores, masks, reviews = [], [], []
    roads = road_scores(predictions, info["stills"], threshold)
    save(out/"roads.csv", roads)
    summaries = [evaluate(e, inputs, predictions, info["predictions"][e["clip"]],
                          extra, out, scores, masks, reviews, threshold) for e in entries]
    for file, rows in (("clips", summaries), ("edges", scores), ("masks", masks), ("review", reviews)):
        save(out/(file+".csv"), rows)
    summary = aggregate(summaries, scores, masks, roads)
    summary.update(threshold=threshold, checkpoint=info["checkpoint"], timing=info["timing"], drafts_sha=digest(drafts))
    (out/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    sheet = []
    for r in reviews:
        if r["reason"] == "edge_check":
            tile = cv2.imread(str(out/r["file"]))
            sheet.append(cv2.resize(np.hstack([tile[:202], tile[202:, 320:]]), (720, 152)))
    if not cv2.imwrite(str(out/"overview.jpg"), np.vstack(sheet)):
        raise OSError("Overview write failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("inputs", "predictions", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--drafts", type=Path, default=Path("results/ml/n_drafts.json"))
    parser.add_argument("--threshold", type=float, default=.5)
    report(**vars(parser.parse_args()))
