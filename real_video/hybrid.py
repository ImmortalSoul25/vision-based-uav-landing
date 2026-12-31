"""13.2Q. Offline image-space candidates only. No labels or simulator state."""
from dataclasses import dataclass
import math

import cv2
import numpy as np

from real_video.evaluation_metrics import available, fitted, support


@dataclass(frozen=True)
class Settings:
    threshold: float = .6
    min_rows: int = 14
    max_residual: float = .12
    max_disagreement: float = .30
    min_fill: float = .35
    max_jump: float = .20
    max_gap: float = .12
    bottom: float = .65
    half_width: float = .15

    def __post_init__(self):
        if (not isinstance(self.min_rows, int) or not 3 <= self.min_rows <= 180
                or not 0 < self.half_width < .5 or not 0 < self.max_gap < math.inf
                or not all(0 < x < 1 for x in (self.threshold, self.max_residual,
                           self.max_disagreement, self.min_fill, self.max_jump, self.bottom))):
            raise ValueError("Invalid hybrid settings")


def lost():
    return {"mode": "LOST"}


def found(row):
    return available(row, "edges")


def exclude(mixed, control, cfg):
    """Suppress only lower-centre, bottom-connected disagreement at network resolution."""
    for p in (mixed, control):
        if p.shape != (180, 320) or not (0 <= p.min() and p.max() <= 1):
            raise ValueError("Invalid probabilities")
    broad, narrow = mixed > cfg.threshold, control > cfg.threshold
    conflict = broad & ~narrow
    h, w = conflict.shape
    conflict[:round(h*cfg.bottom)] = False
    margin = round(w*(.5-cfg.half_width))
    conflict[:, :margin] = False
    conflict[:, w-margin:] = False
    _, components = cv2.connectedComponents(conflict.astype(np.uint8))
    touch = np.unique(components[-1])
    return broad & ~np.isin(components, touch[touch != 0])


def boundaries(mask, size, cfg):
    """Outer spans across small occlusions, Huber fit and robust residual test."""
    w, h = size
    if mask.shape != (180, 320) or mask.dtype != bool or w <= 0 or h <= 0:
        raise ValueError("Invalid boundary input")
    if not mask.any():
        return lost()
    _, ids, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    region = ids == 1+stats[1:, cv2.CC_STAT_AREA].argmax()
    left, right = region.argmax(1), 319-region[:, ::-1].argmax(1)
    span = right-left+1
    rows = np.flatnonzero((left > 0) & (right < 319) & (span >= 6)
                          & (region.sum(1) >= .55*span))
    run = max(np.split(rows, np.flatnonzero(np.diff(rows) > 3)+1), key=len)
    if len(run) < cfg.min_rows:
        return lost()
    y = (run+.5)*h/180-.5
    result = dict(mode="GEOMETRY_ONLY")
    for side, cols in (("left", left), ("right", right)):
        # Fit in network pixels so the robust distance scale is resolution independent.
        dy, dx, y0, x0 = cv2.fitLine(np.column_stack((run, cols[run])).astype(np.float32),
                                     cv2.DIST_HUBER, 0, .01, .01).ravel().astype(float)
        if abs(dy) < 1e-6:
            return lost()
        pred = x0 + (run-y0)*dx/dy
        residual = np.percentile(abs(pred-cols[run])/span[run], 75)
        if residual > cfg.max_residual:
            return lost()
        a = dx/dy*(w/320)/(h/180)
        b = (pred[0]+.5)*w/320-.5-a*y[0]
        for key, value in zip(("a", "b", "y_min", "y_max"), (a, b, y[0], y[-1])):
            result[f"{side}_{key}"] = float(value)
    l, r = fitted(result, y[[0, -1]])
    if (l < 0).any() or (r >= w).any() or (r <= l).any() or r[-1]-l[-1] < .9*(r[0]-l[0]):
        return lost()
    return result


def discrepancy(first, second):
    """Median worst-side separation divided by mean local width on shared support."""
    if not found(first) or not found(second):
        return None
    lo, hi = support(first)
    start, end = support(second)
    top, bottom = max(lo, start), min(hi, end)
    if bottom-top < max(2, .2*min(hi-lo, end-start)):
        return None
    y = np.linspace(top, bottom, 17)
    a, b = fitted(first, y), fitted(second, y)
    width = (a[1]-a[0]+b[1]-b[0])/2
    if not np.isfinite(width).all() or (a[1] <= a[0]).any() or (b[1] <= b[0]).any():
        return None
    return float(np.median(np.max(abs(a-b), axis=0)/width))


def fill(row, mask, size):
    """Fraction of samples inside the proposed corridor supported by the mask."""
    if not found(row):
        return 0.
    w, h = size
    lo, hi = support(row)
    if not np.isfinite([lo, hi]).all() or hi-lo < 2:
        return 0.
    y = np.linspace(lo, hi, 24)
    left, right = fitted(row, y)
    if not np.isfinite([left, right]).all() or (right <= left).any():
        return 0.
    x = left[:, None]+(right-left)[:, None]*np.linspace(.1, .9, 13)
    ix, iy = np.floor((x+.5)*320/w).astype(int), np.floor((y+.5)*180/h).astype(int)
    valid = (ix >= 0) & (ix < 320) & (iy[:, None] >= 0) & (iy[:, None] < 180)
    return float(np.mean(valid & mask[iy.clip(0, 179)[:, None], ix.clip(0, 319)]))


class Hybrid:
    """One instance per chronological clip. Never propagate stale edges."""
    def __init__(self, size, cfg=Settings()):
        self.size, self.cfg = size, cfg
        self.previous, self.time = lost(), None

    def process(self, t, classical, mixed, control):
        if not math.isfinite(t) or t < 0 or (self.time is not None and t <= self.time):
            raise ValueError("Nonmonotonic timestamp")
        cfg = self.cfg
        if mixed is None or control is None:
            self.previous, self.time = lost(), t
            return lost(), lost(), lost(), None, dict(reason="missing", stable=False)
        mask = exclude(mixed, control, cfg)
        neural = boundaries(mask, self.size, cfg)
        delta = discrepancy(classical, neural)
        choice = classical if found(classical) else neural
        broad = fill(choice, mask, self.size)
        narrow = fill(choice, control > cfg.threshold, self.size)
        if not found(choice):
            reason = "no_pair"
        elif broad < cfg.min_fill or narrow < .1:
            reason = "unsupported"
        elif delta is not None and delta > cfg.max_disagreement:
            reason = "disagreement"
        elif found(classical):
            reason = "classical"
        elif narrow >= cfg.min_fill:
            reason = "fallback"
        else:
            reason = "weak_fallback"
        candidate = choice if reason in ("classical", "fallback") else lost()
        jump = discrepancy(self.previous, candidate)
        stable = jump is not None and jump <= cfg.max_jump and t-self.time <= cfg.max_gap
        self.previous, self.time = candidate, t
        return neural, candidate, candidate if stable else lost(), mask, dict(
            reason=reason, stable=stable, discrepancy=delta, broad=broad, narrow=narrow, jump=jump)
