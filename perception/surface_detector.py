"""Offline exterior-edge experiment for paved surfaces surrounded by vegetation."""

from dataclasses import dataclass
import math

import cv2
import numpy as np

from perception.preprocessing import gaussian_smoothing


@dataclass(frozen=True)
class SurfaceConfig:
    width: int = 480
    thresholds: tuple[float, ...] = (.05, .10, .16)
    min_score: float = .62
    max_jump: float = .09
    memory_s: float = .25
    max_start_fraction: float = .75

    def __post_init__(self):
        if (type(self.width) is not int or self.width < 128 or not self.thresholds
                or any(not 0 < t < 1 for t in self.thresholds)
                or not 0 < self.min_score <= 1 or not 0 < self.max_jump < 1
                or not 0 < self.max_start_fraction <= 1
                or not math.isfinite(self.memory_s) or self.memory_s <= 0):
            raise ValueError("Invalid surface detector configuration")


def chroma(image: np.ndarray, width: int) -> np.ndarray:
    """Positive for green or yellow verges, weaker on red tracks and neutral paving."""
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3
            or image.shape[2] != 3 or min(image.shape[:2]) < 32):
        raise ValueError("Expected uint8 BGR frame")
    h, w = image.shape[:2]
    if round(h*width/w) < 32:
        raise ValueError("Unsupported panorama")
    small = cv2.resize(image, (width, round(h*width/w)), interpolation=cv2.INTER_AREA)
    b, g, r = cv2.split(gaussian_smoothing(small, 3).astype(np.float32))
    return (g-b-.65*np.maximum(r-g, 0)) / (np.maximum(np.maximum(g, b), r)+12)


def regions(signal: np.ndarray, threshold: float) -> np.ndarray:
    """Bridge thin paint and remove isolated patches. White paint belongs to the surface."""
    size = max(3, round(signal.shape[1]/100) | 1)
    kernel = np.ones((3, size), np.uint8)
    mask = (signal < threshold).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    # Remove border runs before sky and paving can merge at the horizon.
    mask[np.minimum.accumulate(mask, axis=1) != 0] = 0
    mask[np.minimum.accumulate(mask[:, ::-1], axis=1)[:, ::-1] != 0] = 0
    # A sharp neck separates a broad background patch from a narrow far end.
    broad = cv2.erode(mask, np.ones((1, max(3, size*5)), np.uint8))
    neck = (broad.sum(axis=1).astype(float)[:-1]-broad.sum(axis=1)[1:]) > .25*mask.shape[1]
    mask[np.flatnonzero(neck)] = 0
    return mask


def candidates(mask: np.ndarray, signal: np.ndarray, *, offset=False, small=False) -> list[dict]:
    """Fit x=a*y+b to paired exterior transitions. Only use rows with two visible verges."""
    h, w = mask.shape
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    output = []
    for k in np.argsort(-stats[1:, cv2.CC_STAT_AREA])[:6]+1:
        x, y, dx, dy, area = stats[k]
        if area < w*h*(.0004 if small else .001) or dx < w*(.025 if small else .06) or dy < h*.035:
            continue
        part = labels[y:y+dy, x:x+dx] == k
        left = x+part.argmax(axis=1)
        right = x+dx-1-part[:, ::-1].argmax(axis=1)
        rows = np.arange(y, y+dy)
        pad = max(3, w//100)
        ok = ((left >= pad) & (right < w-pad) & (right-left > w*(.012 if small else .035))
              & (part.sum(axis=1) > .82*(right-left)))
        points = np.column_stack((left, right))[ok]
        rows = rows[ok]
        count = len(rows)
        if count < max(8, .035*h):
            continue
        # Remove isolated contour protrusions using joint residuals on both edges.
        for _ in range(3):
            design = np.column_stack((rows, np.ones(len(rows))))
            fit = np.linalg.lstsq(design, points, rcond=None)[0]
            error = np.abs(design@fit-points).max(axis=1)
            good = error <= max(.009*w, min(.035*w, 2.5*np.median(error)))
            if good.all() or good.sum() < 8:
                break
            rows, points = rows[good], points[good]
        design = np.column_stack((rows, np.ones(len(rows))))
        fit = np.linalg.lstsq(design, points, rcond=None)[0]
        ends = (design@fit)[[0, -1]]
        widths = ends[:, 1]-ends[:, 0]
        if not offset and (fit[0, 0] > 0 or fit[0, 1] < 0):
            continue
        span = rows[-1]-rows[0]+1
        if (span < .035*h or widths[0] < 0 or widths[1] < (.028 if small else .07)*w
                or widths[1]-widths[0] < (.012 if small else .03)*w or len(rows)/span < .65):
            continue
        l, r = points.T
        contrast = min(np.median(signal[rows, l-pad]-signal[rows, l+pad]),
                       np.median(signal[rows, r+pad]-signal[rows, r-pad]))
        if contrast < .045:
            continue
        residual = np.abs(design@fit-points).mean()/w
        if residual > .025:
            continue
        score = (.30*min(1., contrast/.18) + .25*len(rows)/count
                 + .20*min(1., span/(.16*h)) + .10*min(1., widths[1]/(.35*w))
                 + .15*max(0., 1-residual/.025))
        output.append(dict(fit=fit, start=rows[0], end=rows[-1], score=float(score)))
    return output


def movement(a: dict, b: dict, width: int) -> float:
    """Largest edge displacement as an image fraction on common rows."""
    lo, hi = max(a["start"], b["start"]), min(a["end"], b["end"])
    if hi <= lo:
        return 1.
    return float(np.max(abs(np.array([[lo, 1], [hi, 1]])@(a["fit"]-b["fit"])))/width)


class SurfaceDetector:
    """One instance per clip. A rejected observation never refreshes track age."""

    def __init__(self, config: SurfaceConfig = SurfaceConfig()):
        self.config = config
        self.last = self.previous = self.shape = None

    def process(self, image: np.ndarray, seconds: float) -> tuple[dict, dict]:
        if not math.isfinite(seconds) or seconds < 0 or (self.last is not None and seconds <= self.last):
            raise ValueError("Expected increasing clip timestamps")
        cfg = self.config
        signal = chroma(image, cfg.width)
        if self.shape is not None and image.shape != self.shape:
            raise ValueError("Reset detector on format change")
        self.shape, self.last = image.shape, seconds
        if self.previous and seconds-self.previous[0] > cfg.memory_s:
            self.previous = None
        options = [c for t in cfg.thresholds for c in candidates(regions(signal, t), signal)]
        info = dict(mode="LOST", geometry_status="no_pair", confidence=0., candidates=len(options),
                    jump=None)
        if not options:
            return info, {}
        # Bottom-only regions may be visible aircraft structure.
        options = [c for c in options if c["start"] <= cfg.max_start_fraction*len(signal)]
        if not options:
            info["geometry_status"] = "bottom_only"
            return info, {}
        for c in options:
            c["jump"] = movement(c, self.previous[1], cfg.width) if self.previous else 0.
            c["rank"] = c["score"]-.15*min(1., c["jump"]/cfg.max_jump)
        best = max(options, key=lambda c: c["rank"])
        info.update(confidence=best["score"], jump=best["jump"] if self.previous else None)
        if best["score"] < cfg.min_score:
            info["geometry_status"] = "weak"
        elif best["jump"] > cfg.max_jump:
            info["geometry_status"] = "jump"
        elif any(c["rank"] >= best["rank"]-.04 and movement(c, best, cfg.width) > .08
                 for c in options):
            info["geometry_status"] = "ambiguous"
        else:
            self.previous = (seconds, best)
            info.update(mode="GEOMETRY_ONLY", geometry_status="accepted")
            sy, sx = np.divide(image.shape[:2], signal.shape)
            lines = {}
            for side, (a, b) in zip(("left", "right"), best["fit"].T):
                lines[side] = dict(a=a*sx/sy, b=(b+.5)*sx-.5-a*sx/sy*(sy-1)/2,
                                   y_min=(best["start"]+.5)*sy-.5, y_max=(best["end"]+.5)*sy-.5)
            return info, lines
        return info, {}
