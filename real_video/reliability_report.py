"""P.9–10. Fixed development comparisons. No parameter selection from clips."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from real_video.adaptation_review import ROOT, blend, draft, read
from real_video.neural_report import checked, pixels, prediction, proxy, report, save

# Small diagnostic regions drawn on unmodified RGB before examining P outputs.
# Coordinates refer to the 320 x 180 cache. These are not full object masks.
REGIONS = [
    ("goaround_02", 255, "nose", [(133,178),(142,155),(158,148),(180,153),(191,178)]),
    ("goaround_02", 315, "nose", [(133,178),(142,155),(158,148),(180,153),(191,178)]),
    ("difficult_02", 239, "nose", [(128,178),(146,143),(168,142),(191,178)]),
    ("difficult_goaround_01", 89, "wing", [(10,143),(100,143),(135,152),(135,174),(10,169)]),
    ("difficult_goaround_01", 89, "taxiway", [(255,78),(315,78),(315,87),(249,87)]),
    ("road_01", 447, "drain", [(179,73),(184,80),(234,160),(228,160)]),
    ("runway_01", 66, "verge", [(195,68),(251,97),(292,168),(252,168)]),
]


def selected(root, mode):
    """Repeat N evaluation at the frozen validation choice, keeping 0.5 intact."""
    settings = json.loads((root/"thresholds.json").read_bytes())[mode]
    threshold = settings["selected"]["threshold"]
    folder = ROOT/"o1" if mode == "mixed" else root
    predictions = folder/(mode+"_pred")
    if json.loads((predictions/"inference.json").read_bytes())["checkpoint"] != settings["checkpoint"]:
        raise ValueError("Threshold and model differ")
    if threshold != .5:
        report(ROOT/"n_inputs", predictions, root/(mode+"_selected"), ROOT/"n_drafts.json", threshold)


def common(tables):
    """Exclude support-dependent ambiguities for every arm, including classical."""
    valid = None
    for table in tables:
        keys = {(r["clip"], r["frame"]) for r in table}
        bad = {(r["clip"], r["frame"]) for r in table
               if r["visibility"] == "absent" or r["result"] == "skip"}
        valid = keys-bad if valid is None else valid & (keys-bad)
    if not valid:
        raise ValueError("No shared references")
    return valid


def compare(root):
    settings = json.loads((root/"thresholds.json").read_bytes())
    refs = json.loads((ROOT/"o_refs.json").read_bytes())
    inputs = ROOT/"n_inputs"
    entries = json.loads((inputs/"clips.json").read_bytes())
    arms, tables, details, diagnostics, sheet = [], [], [], [], []
    for mode, config in settings.items():
        folder = ROOT/"o1" if mode == "mixed" else root
        pred = folder/(mode+"_pred")
        meta = json.loads((pred/"inference.json").read_bytes())
        checked(inputs/"clips.json", meta["inputs"])
        for t in dict.fromkeys([.5, config["selected"]["threshold"]]):
            run = folder/(mode+"_report") if t == .5 else root/(mode+"_selected")
            summary = json.loads((run/"summary.json").read_bytes())
            if (summary["checkpoint"] != config["checkpoint"] or meta["checkpoint"] != config["checkpoint"]
                    or summary.get("threshold", .5) != t or summary["frames"] != sum(e["frames"] for e in entries)):
                raise ValueError("Incorrect replay")
            checked(ROOT/"n_drafts.json", summary["drafts_sha"])
            arms.append((mode, t, summary, pred, meta))
            tables.append(read(run/"edges.csv"))
    shared = common(tables)
    tail, examples = [], []
    for e in entries:
        clip = e["clip"]
        rgb = np.load(checked(inputs/clip/"rgb.npy", e["rgb_hash"]), mmap_mode="r")
        ref = refs[clip]
        if e["sha256"] != ref["sha256"]:
            raise ValueError("Draft source changed")
        maps = {}
        for mode, t, _, pred, meta in arms:
            if mode not in maps:
                maps[mode] = prediction(pred/(clip+".npy"), meta["predictions"][clip], rgb.shape[:3])
            plane = maps[mode][ref["frame"]]
            details.append(dict(model=mode, threshold=t, clip=clip, **pixels(plane > t, draft(ref))))
        if clip == "goaround_02":
            for mode, t, *_ in arms:
                window = maps[mode][240:360] > t
                if len(window) != 120:
                    raise ValueError("Incomplete diagnostic window")
                tail.append(dict(model=mode, threshold=t, frames=len(window),
                                 nonempty=int(window.any((1, 2)).sum()), pixels=int(window.sum()),
                                 fitted=sum(proxy(m, e["width"], e["height"])["mode"] == "GEOMETRY_ONLY"
                                            for m in window)))
        for name, frame in (("goaround_02", 270), ("goaround_02", 277), ("difficult_02", 119),
                            ("road_01", 447), ("runway_01", 66)):
            if name != clip:
                continue
            row = []
            for label in ("Source", "mixed", "control", "balanced"):
                tile = (cv2.cvtColor(rgb[frame], cv2.COLOR_RGB2BGR) if label == "Source"
                        else blend(rgb[frame], maps[label][frame] > .5))
                tile = cv2.copyMakeBorder(tile, 24, 0, 0, 0, cv2.BORDER_CONSTANT)
                title = f"{clip} #{frame}" if label == "Source" else label
                cv2.putText(tile, title, (6, 17), 0, .48, (255,255,255), 1, cv2.LINE_AA)
                row.append(tile)
            examples.append(np.hstack(row))
        for name, frame, category, vertices in REGIONS:
            if name != clip:
                continue
            region = np.zeros((180, 320), np.uint8)
            pts = np.array(vertices, np.int32)
            cv2.fillPoly(region, [pts], 1)
            region = region.astype(bool)
            panels = [cv2.cvtColor(rgb[frame], cv2.COLOR_RGB2BGR)]
            cv2.polylines(panels[0], [pts], True, (0, 180, 255), 1)
            for mode, t, *_ in arms:
                mask = maps[mode][frame] > t
                diagnostics.append(dict(model=mode, threshold=t, clip=clip, frame=frame,
                                        region=category, fraction=mask[region].mean(),
                                        fitted=proxy(mask, e["width"], e["height"])["mode"]))
                if t == .5:
                    panels.append(blend(rgb[frame], mask))
            sheet.append(np.hstack(panels))
    results = []
    for (mode, t, summary, *_), table in zip(arms, tables):
        def matches(model):
            return sum(r["model"] == model and (r["clip"], r["frame"]) in shared
                       and r["result"] == "match" for r in table)
        groups = summary["pixels"]
        ious = [r["iou"] for r in details if r["model"] == mode and r["threshold"] == t]
        results.append(dict(model=mode, threshold=t, common=len(shared), matches=matches("proxy"),
                            classical=matches("surface"), polygon=groups["visual_draft_480"]["micro_iou"],
                            mean_draft=np.mean(ious), aircraft_fp=groups["draft"]["aircraft_fp"],
                            detailed_iou=groups["draft"]["micro_iou"],
                            absent_edges=summary["edges"]["visual_absence_draft"]["proxy"].get("false_alarm", 0),
                            absent_pixels=groups["visual_absence_draft"]["fp"],
                            road_recall=groups["reviewed_roads"]["recall"], toggles=summary["toggle"]))
    save(root/"results.csv", results)
    save(root/"tail.csv", tail)
    if not cv2.imwrite(str(root/"examples.jpg"), np.vstack(examples)):
        raise OSError("Example image not saved")
    save(root/"regions.csv", diagnostics)
    save(root/"drafts.csv", details)
    if not cv2.imwrite(str(root/"regions.jpg"), np.vstack(sheet)):
        raise OSError("Review image not saved")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--selected", choices=["mixed", "control", "balanced"])
    args = parser.parse_args()
    if args.selected:
        selected(args.root, args.selected)
    else:
        compare(args.root)
