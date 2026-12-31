"""R.6–8. Offline exterior-edge recovery for small and offset surfaces."""
from dataclasses import dataclass
import math

import numpy as np

from perception.surface_detector import candidates, chroma, regions
from real_video.evaluation_metrics import fitted, support
from real_video.hybrid import discrepancy, found, lost


@dataclass(frozen=True)
class RecoveryConfig:
    width: int = 480
    thresholds: tuple = (.03, .05, .08, .10, .13, .16, .19)
    max_top: float = .55
    min_score: float = .72
    agreement: float = .12
    max_change: float = .35
    memory_s: float = .12

    def __post_init__(self):
        if (not isinstance(self.width, int) or self.width < 128 or len(set(self.thresholds)) < 2
                or not all(0 < v < 1 for v in (*self.thresholds, self.max_top, self.min_score,
                                                self.agreement, self.max_change))
                or not 0 < self.memory_s < math.inf):
            raise ValueError("Invalid recovery configuration")


def native_pair(option, shape, size):
    """Map x=a*y+b back through half-pixel-centred resize."""
    sy, sx = np.divide(size[::-1], shape)
    row = dict(mode="GEOMETRY_ONLY")
    for side, (a, b) in zip(("left", "right"), option["fit"].T):
        for key, value in (("a", a*sx/sy), ("b", (b+.5)*sx-.5-a*sx/sy*(sy-1)/2),
                           ("y_min", (option["start"]+.5)*sy-.5), ("y_max", (option["end"]+.5)*sy-.5)):
            row[side+"_"+key] = float(value)
    return row


def recover(signal, size, cfg):
    """Rank by joint contrast, span and residual. Count distinct threshold votes."""
    h, w = signal.shape
    options = []
    for t in cfg.thresholds:
        for c in candidates(regions(signal, t), signal, offset=True, small=True):
            if c["start"] > h*cfg.max_top or c["score"] < cfg.min_score:
                continue
            row = native_pair(c, signal.shape, size)
            endpoints = fitted(row, np.array(support(row)))
            if (endpoints < 0).any() or (endpoints >= size[0]).any():
                continue
            rank = c["score"] + .18*(c["end"]-c["start"])/h
            options.append((rank, t, row))
    if not options:
        return lost(), dict(votes=0, reason="no_support")
    rank, threshold, best = max(options, key=lambda c: c[0])
    votes, gaps = {threshold}, []
    ambiguous = False
    for score, t, row in options:
        if row is best:
            continue
        gap = discrepancy(best, row)
        if gap is not None and gap <= cfg.agreement:
            votes.add(t)
            gaps.append(gap)
        elif score >= rank-.035 and (gap is None or gap > .30):
            ambiguous = True
    reason = "ambiguous" if ambiguous else "single" if len(votes) < 2 else "supported"
    return best, dict(reason=reason, votes=len(votes), spread=float(np.median(gaps)) if gaps else None,
                      rank=float(rank))


def refine(pair, signal, size):
    """Fit signed exterior transitions near existing edges, never extend row support."""
    if not found(pair):
        return lost()
    h, w = signal.shape
    sy, sx = size[1]/h, size[0]/w
    lo, hi = support(pair)
    rows = np.arange(math.ceil((lo+.5)/sy-.5), math.floor((hi+.5)/sy-.5)+1)
    if len(rows) < 8:
        return pair
    y = (rows+.5)*sy-.5
    edges = (fitted(pair, y)+.5)/sx-.5
    offsets = np.arange(-6, 7)
    updated = pair.copy()
    for name, x, sign in zip(("left", "right"), edges, (-1, 1)):
        ix = np.rint(x).astype(int)[:, None]+offsets
        pos = ix.clip(2, w-3)
        gradient = sign*(signal[rows[:, None], pos+2]-signal[rows[:, None], pos-2])
        radius = np.clip(.06*(edges[1]-edges[0]), 1, 6)
        gradient[(ix != pos) | (abs(offsets) > radius[:, None])] = -1
        pick = np.argmax(gradient-.012*abs(offsets), axis=1)
        idx = np.arange(len(y))
        use = gradient[idx, pick] >= .055
        if use.sum() < max(6, .6*len(rows)):
            continue
        shift = (ix[idx, pick]-x)[use]
        if np.median(abs(shift-np.median(shift))) > 2:
            continue
        a, b = np.polyfit(y[use], (ix[idx, pick][use]+.5)*sx-.5, 1)
        updated[name+"_a"], updated[name+"_b"] = float(a), float(b)
    gap = discrepancy(pair, updated)
    return updated if gap is not None and gap < .07 else pair


class Recovery:
    """Use current imagery only for output. Prior candidates can veto a recovery."""
    def __init__(self, cfg=RecoveryConfig()):
        self.cfg = cfg
        self.last = self.shape = None
        self.previous = lost()

    def process(self, image, seconds, original):
        if not math.isfinite(seconds) or seconds < 0 or (self.last is not None and seconds <= self.last):
            raise ValueError("Invalid timestamp")
        cfg = self.cfg
        signal = chroma(image, cfg.width)
        if self.shape is not None and image.shape != self.shape:
            raise ValueError("Reset on format change")
        size = image.shape[1], image.shape[0]
        raw, diag = (original, dict(reason="original")) if found(original) else recover(signal, size, cfg)
        gated = raw
        if not found(original):
            if diag["reason"] != "supported":
                gated = lost()
            elif found(self.previous) and seconds-self.last <= cfg.memory_s:
                jump = discrepancy(self.previous, raw)
                diag["motion"] = jump
                if jump is None or jump > cfg.max_change:
                    gated = lost()
                    diag["reason"] = "motion"
        self.last, self.shape, self.previous = seconds, image.shape, raw
        return raw, gated, refine(gated, signal, size), diag
