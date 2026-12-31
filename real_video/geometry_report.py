"""R.9–10. Compare fixed Q references and new drafts separately."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from real_video.adaptation_review import ROOT, read
from real_video.evaluation_metrics import fitted, measure, support
from real_video.geometry_replay import METHODS
from real_video.geometry_review import convert
from real_video.hybrid import discrepancy, found
from real_video.neural_report import checked, references, save
from real_video.reliability_report import common


def summary(scores, group, method):
    selected = [s for s in scores if s["group"] == group and s["model"] == method]
    positive = [s for s in selected if s["visibility"] in ("partial", "full")]
    matched = [s for s in positive if s["result"] == "match"]
    measured = [s["center_pct_image"] for s in positive if "center_pct_image" in s]
    return dict(group=group, model=method, positives=len(positive), matches=len(matched),
                strong=sum(int(s["coverage"] >= .5) for s in matched),
                outputs=sum(int(s["available"]) for s in positive),
                absent=sum(s["visibility"] == "absent" for s in selected),
                false_alarm=sum(s["result"] == "false_alarm" for s in selected),
                center_samples=len(measured), median_center_pct=np.median(measured) if measured else None)


def tile(rgb, row, label, size, name):
    scale = [320/size[0], 180/size[1]]
    panels = []
    for method, color in zip(("classical", "gated", "refined"), ((255, 220, 0), (0, 190, 255), (0, 245, 70))):
        panel = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if label:
            for key in ("left", "right"):
                if label.get(key):
                    pts = np.rint((np.array(label[key])+.5)*scale-.5).astype(np.int32)
                    cv2.polylines(panel, [pts], False, (255, 0, 255), 2)
        pair = row[method]
        if found(pair):
            y = np.array(support(pair))
            x = fitted(pair, y)
            for j, side in enumerate([*x, x.mean(0)]):
                pts = np.rint((np.column_stack((side, y))+.5)*scale-.5).astype(np.int32)
                cv2.line(panel, *pts, color if j < 2 else (255, 255, 255), 1, cv2.LINE_AA)
        title = {"classical": f"{name} #{row['frame']} original",
                 "gated": "Consensus / "+row["reason"], "refined": "Gradient refinement"}[method]
        panel = cv2.copyMakeBorder(panel, 22, 0, 0, 0, cv2.BORDER_CONSTANT)
        cv2.putText(panel, title, (4, 16), 0, .43, (255, 255, 255), 1, cv2.LINE_AA)
        panels.append(panel)
    return np.hstack(panels)


def report(folder, drafts, out):
    cv2.setNumThreads(1)
    base, p = ROOT/"n_inputs", ROOT/"p1"
    reports = [ROOT/"o1/mixed_report", p/"control_report", p/"balanced_report"]
    reports.extend(p/(m+"_selected") for m in ("mixed", "control", "balanced"))
    cohort = common([read(f/"edges.csv") for f in reports])
    if len(cohort) != 55:
        raise ValueError("Unexpected Q cohort")
    records = json.loads(drafts.read_bytes())
    extra = json.loads((ROOT/"n_drafts.json").read_bytes())
    entries = json.loads((base/"clips.json").read_bytes())
    if {r["clip"] for r in records} != {e["clip"] for e in entries}:
        raise ValueError("Unexpected draft sources")
    out.mkdir(parents=True)
    scores, failures, clips, pages, new, timing = [], [], [], [], [], []
    for e in entries:
        name = e["clip"]
        size = e["width"], e["height"]
        source = base/name
        logs = list(map(json.loads, checked(source/"frames.jsonl", e["log_hash"]).read_bytes().splitlines()))
        rgb = np.load(checked(source/"rgb.npy", e["rgb_hash"]), mmap_mode="r")
        rows = list(map(json.loads, (folder/(name+".jsonl")).read_bytes().splitlines()))
        if len(rows) != len(logs) or len(rows) != len(rgb):
            raise ValueError("Missing frames")
        labels = references(e, extra, logs)
        fresh = {}
        for r in records:
            if r["clip"] != name:
                continue
            i = r["frame"]
            if not 0 <= i < len(rows) or i in labels or i in fresh:
                raise ValueError("Invalid or duplicate draft")
            fresh[i] = convert(r, e, logs[i])
        file = out/(name+".mp4")
        writer = cv2.VideoWriter(str(file), cv2.VideoWriter_fourcc(*"mp4v"), e["fps"], (960, 202))
        if not writer.isOpened():
            raise OSError(file)
        try:
            for i, row in enumerate(rows):
                if (i != row["frame"] or abs(row["timestamp"]-logs[i]["timestamp_s"]) > 1e-6
                        or row["classical"] != logs[i]["surface"]):
                    raise ValueError("Replay alignment changed")
                timing.append(row["extra_ms"])
                label = fresh.get(i, labels.get(i))
                image = tile(rgb[i], row, label, size, name)
                writer.write(image)
                if not label:
                    continue
                if i in fresh:
                    new.append(image)
                elif (name, str(i)) not in cohort and label["visibility"] != "absent":
                    continue
                group = "new" if i in fresh else "Q"
                if label["visibility"] == "uncertain":
                    continue
                results = {}
                for method in METHODS:
                    score = measure(row[method], label, "edges", e)
                    scores.append(dict(group=group, clip=name, model=method, **score))
                    results[method] = score["result"]
                if group == "Q" and results["classical"] not in ("match", "negative"):
                    pages.append(image)
                    failures.append(dict(clip=name, frame=i, original_reason=row["classical"]["geometry_status"],
                                         decision=row["reason"], votes=row.get("votes"), **results))
        finally:
            writer.release()
        reader = cv2.VideoCapture(str(file))
        count = 0
        while reader.read()[0]:
            count += 1
        reader.release()
        if count != len(rows):
            raise ValueError("Review frame count changed")
        for method in METHODS:
            pairs = [r[method] for r in rows]
            jumps = [d for x, y in zip(pairs, pairs[1:]) if (d := discrepancy(x, y)) is not None]
            clips.append(dict(clip=name, model=method, frames=count, available=sum(map(found, pairs)),
                              transitions=sum(found(x) != found(y) for x, y in zip(pairs, pairs[1:])),
                              measured_steps=len(jumps), p95_motion=np.percentile(jumps, 95) if jumps else None,
                              tail=sum(map(found, pairs[240:360])) if name == "goaround_02" else 0))
    totals = [summary(scores, group, method) for group in ("Q", "new") for method in METHODS]
    if totals[0]["matches"] != 41 or totals[0]["positives"] != 55:
        raise ValueError("Original reference mismatch")
    for key, items in (("scores", scores), ("comparison", totals), ("clips", clips), ("failures", failures)):
        save(out/(key+".csv"), items)
    for key, images in (("failures", pages), ("drafts", new)):
        if not cv2.imwrite(str(out/(key+".jpg")), np.vstack(images)):
            raise OSError("Image write failure")
    aggregates = {m: {k: sum(r[k] for r in clips if r["model"] == m)
                      for k in ("frames", "available", "transitions", "tail")} for m in METHODS}
    (out/"summary.json").write_text(json.dumps(dict(results=totals, clips=aggregates,
        ms=np.percentile(timing, [50, 95]).tolist()), indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("drafts", type=Path)
    parser.add_argument("out", type=Path)
    report(**vars(parser.parse_args()))
