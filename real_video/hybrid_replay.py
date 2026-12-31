"""13.2Q. Replay from immutable N/O/P caches. Drafts used only in scoring."""
import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from real_video.adaptation_review import ROOT, draft, read
from real_video.evaluation_metrics import fitted, measure, support
from real_video.hybrid import Hybrid, Settings, found
from real_video.neural_report import (Frame, Label, checked, native, pixels, prediction, proxy,
                                      references, save)
from real_video.reliability_report import common

METHODS = ("classical", "proxy", "robust", "hybrid", "temporal", "advisory")


def archives(root):
    """Select the highest IoU, best recall and fewest false frames near peak IoU."""
    selection = {}
    for mode in ("control", "balanced"):
        rows = json.loads((root/(mode+".json")).read_bytes())
        for r in rows:
            checked(root/f"{mode}_{r['epoch']}.pt", r["sha256"])
        best = max(r["validation"]["iou"] for r in rows)
        near = [r for r in rows if r["validation"]["iou"] >= .95*best]
        selection[mode] = dict(
            overlap=max(rows, key=lambda r: r["validation"]["iou"]),
            recall=max(near, key=lambda r: r["validation"]["recall"]),
            rejection=min(near, key=lambda r: (r["validation"]["false_frames"], -r["validation"]["iou"])))
    (root/"candidates.json").write_text(json.dumps(selection, indent=2))
    return selection


def draw(rgb, mask, methods, caption, size):
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    neural, hybrid = image.copy(), image.copy()
    neural[mask] = .6*neural[mask]+np.array([0, 100, 0])
    for tile, name, color in ((image, "classical", (255, 255, 0)),
                              (neural, "robust", (255, 255, 255)),
                              (hybrid, "hybrid", (0, 150, 255)),
                              (hybrid, "temporal", (0, 255, 0))):
        row = methods[name]
        if found(row):
            y = np.array(support(row))
            for x in fitted(row, y):
                points = (np.column_stack((x, y))+.5)*[320/size[0], 180/size[1]]-.5
                cv2.line(tile, *np.rint(points).astype(int), color, 2)
    out = cv2.copyMakeBorder(np.hstack((image, neural, hybrid)), 24, 0, 0, 0, cv2.BORDER_CONSTANT)
    for j, title in enumerate((caption, "Mask + robust edges", "Orange hybrid / green confirmed")):
        cv2.putText(out, title, (j*320+4, 17), 0, .43, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def summarize(scores, cohort):
    totals = []
    for name in METHODS:
        rows = [r for r in scores if r["model"] == name]
        pos = [r for r in rows if (r["clip"], str(r["frame"])) in cohort]
        if len(pos) != len(cohort):
            raise ValueError("Reference set changed")
        eligible = [r for r in pos if r["available"]]
        matches = [r for r in pos if r["result"] == "match"]
        totals.append(dict(model=name, references=len(pos), matches=len(matches), outputs=len(eligible),
                           rejected=len(pos)-len(eligible), ambiguous=sum(r["result"] == "skip" for r in pos),
                           strong=sum(bool(r["coverage"] >= .5) for r in matches),
                           absent=sum(r["result"] == "false_alarm" for r in rows)))
    return totals


def evaluate(out: Path, cfg=Settings()):
    cv2.setNumThreads(1)
    inputs, p = ROOT/"n_inputs", ROOT/"p1"
    sources = (ROOT/"o1/mixed_pred", p/"control_pred")
    entries = json.loads((inputs/"clips.json").read_bytes())
    settings = json.loads((p/"thresholds.json").read_bytes())
    info = []
    for mode, folder in zip(("mixed", "control"), sources):
        meta = json.loads((folder/"inference.json").read_bytes())
        checked(inputs/"clips.json", meta["inputs"])
        if meta["checkpoint"] != settings[mode]["checkpoint"]:
            raise ValueError("Changed prediction checkpoint")
        info.append(meta)
    reports = [ROOT/"o1/mixed_report", p/"control_report", p/"balanced_report"]
    reports.extend(p/(m+"_selected") for m in ("mixed", "control", "balanced"))
    cohort = common([read(f/"edges.csv") for f in reports])
    if len(cohort) != 55:
        raise ValueError("Missing P references")
    extra = json.loads((ROOT/"n_drafts.json").read_bytes())
    refs = json.loads((ROOT/"o_refs.json").read_bytes())
    out.mkdir(parents=True)
    scores, rows, masks, sheet, clips = [], [], [], [], []
    for e in entries:
        name, n = e["clip"], e["frames"]
        size = (e["width"], e["height"])
        cache = inputs/name
        logs = [json.loads(s) for s in checked(cache/"frames.jsonl", e["log_hash"]).read_bytes().splitlines()]
        rgb = np.load(checked(cache/"rgb.npy", e["rgb_hash"]), mmap_mode="r")
        if (len(logs) != n or rgb.shape != (n, 180, 320, 3) or e["box"] != [0, 0, 320, 180]
                or refs[name]["sha256"] != e["sha256"]):
            raise ValueError("Invalid input identity or geometry")
        maps = [prediction(folder/(name+".npy"), meta["predictions"][name], rgb.shape[:3])
                for folder, meta in zip(sources, info)]
        labels = references(e, extra, logs)
        tracker = Hybrid(size, cfg)
        path = out/(name+".mp4")
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), e["fps"], (960, 204))
        if not writer.isOpened():
            raise OSError(path)
        local = []
        try:
            for i, log in enumerate(logs):
                if i != log["frame"]:
                    raise ValueError("Frame index mismatch")
                t = log["timestamp_s"]
                a, b = maps[0][i], maps[1][i]
                start = perf_counter()
                fit, pair, confirmed, mask, diag = tracker.process(t, log["surface"], a, b)
                elapsed = (perf_counter()-start)*1000
                methods = dict(classical=log["surface"], proxy=proxy(a > cfg.threshold, *size),
                               robust=fit, hybrid=pair, temporal=confirmed,
                               advisory=log["surface"] if found(log["surface"]) else confirmed)
                local.append(dict(clip=name, frame=i, seconds=t, ms=elapsed, **diag,
                                  **{"pair_"+k: v for k, v in pair.items()},
                                  **{k: int(found(v)) for k, v in methods.items()}))
                if i in labels:
                    for key, candidate in methods.items():
                        scores.append(dict(clip=name, model=key, **measure(candidate, labels[i], "edges", e)))
                tile = draw(rgb[i], mask, methods, f"{name} #{i} {diag['reason']}", size)
                writer.write(tile)
                if i == refs[name]["frame"] or (name, i) == ("difficult_02", 119):
                    if i == refs[name]["frame"]:
                        truth = draft(refs[name])
                        sheet.append(tile)
                    else:
                        frame = Frame(i, t, log["clock"], np.empty((*size[::-1], 3), np.uint8))
                        label = Label(e["sha256"], frame)
                        truth = label.verify(label.doc)
                    for key, m in (("mixed", a > cfg.threshold), ("control", b > cfg.threshold), ("local", mask)):
                        pred = native(m, size) if truth.shape != m.shape else m
                        masks.append(dict(clip=name, frame=i, model=key, **pixels(pred, truth)))
        finally:
            writer.release()
        reader = cv2.VideoCapture(str(path))
        count = 0
        while reader.read()[0]:
            count += 1
        reader.release()
        if count != n:
            raise OSError("Output decode mismatch")
        rows.extend(local)
        clips.append(dict(clip=name, frames=n, **{k: sum(r[k] for r in local) for k in METHODS},
                          **{k+"_toggles": sum(a[k] != b[k] for a, b in zip(local, local[1:])) for k in METHODS}))
        print(name, n, flush=True)
    totals = summarize(scores, cohort)
    for name, records in (("frames", rows), ("scores", scores), ("clips", clips), ("masks", masks),
                          ("comparison", totals)):
        save(out/(name+".csv"), records)
    summary = dict(settings=asdict(cfg), frames=len(rows), checkpoints=[m["checkpoint"] for m in info],
                   outcomes=Counter(r["reason"] for r in rows), comparison=totals,
                   tail={k: sum(r[k] for r in rows if r["clip"] == "goaround_02" and r["frame"] >= 240)
                         for k in METHODS}, ms=np.percentile([r["ms"] for r in rows], [50, 95]).tolist())
    (out/"summary.json").write_text(json.dumps(summary, indent=2))
    if not cv2.imwrite(str(out/"review.jpg"), np.vstack(sheet)):
        raise OSError("Review write failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--archives", action="store_true")
    args = parser.parse_args()
    if args.archives:
        archives(args.folder)
    else:
        evaluate(args.folder)
