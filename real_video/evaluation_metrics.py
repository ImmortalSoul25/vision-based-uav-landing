"""13.1F. Image-space matching for one labeled surface per frame."""

import math

import cv2
import numpy as np

METHODS = ("edges", "HSV", "Contrast")
LIMITS = {"edges": (.05, .10, .20), "HSV": (.25, .50, .75), "Contrast": (.25, .50, .75)}


def available(row: dict, method: str) -> bool:
    if method == "edges":
        return row["mode"] == "GEOMETRY_ONLY"
    flag = row[method+"_candidate"]
    if str(flag) not in ("True", "False"):
        raise ValueError("Invalid candidate flag")
    return str(flag) == "True"


def polygon_iou(a, b, width: int, height: int) -> float:
    """Pixel-mask overlap, including boundary pixels."""
    masks = []
    for pts in (a, b):
        points = np.asarray(pts, dtype=float)
        if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 3
                or not np.isfinite(points).all() or (points < 0).any()
                or (points >= [width, height]).any()):
            raise ValueError("Invalid polygon")
        mask = np.zeros((height, width), np.uint8)
        cv2.fillPoly(mask, [np.rint(points).astype(np.int32)], 1)
        masks.append(mask)
    return cv2.countNonZero(masks[0] & masks[1]) / cv2.countNonZero(masks[0] | masks[1])


def support(row: dict) -> tuple[float, float]:
    return (max(float(row[s+"_y_min"]) for s in ("left", "right")),
            min(float(row[s+"_y_max"]) for s in ("left", "right")))


def fitted(row: dict, y):
    return np.array([float(row[s+"_a"])*y + float(row[s+"_b"]) for s in ("left", "right")])


def edge_errors(row: dict, label: dict, width: int) -> dict:
    """Compare x(y) on shared rows only. Never extend any edge beyond its support."""
    boundaries = []
    for side in ("left", "right"):
        pts = np.array(label[side], dtype=float)
        if pts[-1, 1] < pts[0, 1]:
            pts = pts[::-1]
        if np.any(np.diff(pts[:, 1]) <= 0):
            return dict(issue="ambiguous_label")
        boundaries.append(pts)
    start = max(p[0, 1] for p in boundaries)
    end = min(p[-1, 1] for p in boundaries)
    if start >= end:
        return dict(issue="ambiguous_label")
    lo, hi = support(row)
    y = np.arange(math.ceil(max(start, lo)), math.floor(min(end, hi))+1)
    if len(y) < 2:
        return dict(issue="no_common_rows")
    truth = np.array([np.interp(y, p[:, 1], p[:, 0]) for p in boundaries])
    spread = truth[1]-truth[0]
    if np.any(spread <= 0):
        return dict(issue="ambiguous_label")
    pred = fitted(row, y)
    if not np.isfinite(pred).all():
        raise ValueError("Invalid fitted edges")
    delta = pred-truth
    left, right = np.mean(abs(delta)/spread, axis=1)
    midpoint = delta.mean(axis=0)
    return dict(rows=len(y), coverage=len(y)/(end-start+1),
                left_mae_px=np.mean(abs(delta[0])), right_mae_px=np.mean(abs(delta[1])),
                center_mae_px=np.mean(abs(midpoint)), center_pct_image=100*np.mean(abs(midpoint))/width,
                center_bias_px=midpoint.mean(), left_fraction=left, right_fraction=right,
                width_ratio=np.mean((pred[1]-pred[0])/spread), worst_edge=max(left, right))


def classify(score: dict, limit: float) -> str:
    """A misplaced prediction contributes both a false detection and a missed target."""
    if score.get("issue") in ("unlabeled", "ambiguous_label"):
        return "skip"
    if score["visibility"] == "absent":
        return "false_alarm" if score["available"] else "negative"
    if not score["available"]:
        return "miss"
    if score.get("issue") == "no_common_rows":
        return "disjoint"
    if score["method"] == "edges":
        if score["worst_edge"] <= limit:
            return "match"
        return "too_narrow" if score["width_ratio"] < 1-2*limit else "misaligned"
    return "match" if score["iou"] >= limit else "low_overlap"


def measure(row: dict, label: dict, method: str, video: dict) -> dict:
    visible = label["visibility"]
    found = available(row, method)
    item = dict(frame=label["frame"], timestamp_s=label["timestamp_s"],
                provenance=label["provenance"], visibility=visible, method=method, available=found)
    if visible == "uncertain":
        item.update(issue="unlabeled")
    elif visible != "absent":
        if method == "edges":
            if not label["left"] or not label["right"]:
                item.update(issue="unlabeled")
            elif found:
                item.update(edge_errors(row, label, video["width"]))
        elif not label["polygon"]:
            item.update(issue="unlabeled")
        elif found:
            quad = [[float(row[f"{method}_{axis}{i}"]) for axis in "xy"] for i in range(4)]
            item["iou"] = polygon_iou(quad, label["polygon"], video["width"], video["height"])
            if label["threshold"]:
                near = np.array(quad[2:][::-1])
                target = sorted(label["threshold"])
                item["threshold_mae_px"] = np.mean(np.linalg.norm(near-target, axis=1))
        else:
            item["iou"] = 0.
    item["result"] = classify(item, LIMITS[method][1])
    return item


def detection_counts(rows: list[dict], limit: float) -> dict:
    results = [classify(s, limit) for s in rows]
    tp, tn = results.count("match"), results.count("negative")
    bad = sum(k in ("too_narrow", "misaligned", "low_overlap", "disjoint") for k in results)
    fp = bad + results.count("false_alarm")
    fn = bad + results.count("miss")
    return dict(limit=limit, eligible=len(rows)-results.count("skip"), skipped=results.count("skip"),
                tp=tp, fp=fp, fn=fn, tn=tn, misplaced=bad,
                precision=tp/(tp+fp) if tp+fp else None, recall=tp/(tp+fn) if tp+fn else None)
