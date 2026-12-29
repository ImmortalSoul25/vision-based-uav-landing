"""Paired, uncalibrated analysis. Boundary fitting is shared by both algorithms."""

from time import perf_counter

import cv2
import numpy as np

from perception.corner_detection import detect_runway_corners
from perception.hybrid_perception import HybridPerception

METHODS = ("HSV", "Contrast")


def analyze(image: np.ndarray) -> tuple[dict, dict, dict]:
    """Return candidate corners, independently validated boundaries and image geometry."""
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or (
            image.dtype != np.uint8 or not image.size):
        raise ValueError("Expected nonempty uint8 BGR image")
    start = perf_counter()
    result, debug = HybridPerception(camera_matrix=None).process(image)
    contrast, _ = detect_runway_corners(image, use_surroundings=True)
    elapsed = (perf_counter()-start)*1000
    candidates = dict(zip(METHODS, (debug["corner_result"], contrast)))
    geometry = result.geometry or {}
    fields = ("reference_y", "left_x", "right_x", "center_x", "runway_width_px",
              "lateral_error_px", "normalized_error", "angular_error_deg")
    row = dict(mode=result.mode.value, geometry_status=debug["geometry_status"],
               paired_ms=elapsed, **{key: geometry.get(key) for key in fields})
    for method, candidate in candidates.items():
        row[method+"_candidate"] = candidate is not None
        row[method+"_agreement"] = candidate["area_agreement"] if candidate else None
        for index in range(4):
            for axis, name in enumerate("xy"):
                row[f"{method}_{name}{index}"] = candidate["corners"][index, axis] if candidate else None
    return row, candidates, debug["boundary_result"] if geometry else {}


def overlay(image: np.ndarray, method: str, analysis: tuple, label: str) -> np.ndarray:
    """Draw only observed line spans. Add captions outside the source image."""
    row, candidates, lines = analysis
    candidate = candidates[method]
    h, w = image.shape[:2]
    width = max(480, w + w%2)
    height = round(h*width/w/2)*2
    canvas = cv2.resize(image, (width, height))
    scale = np.array([width/w, height/h])
    stroke = max(2, width//500)
    green, amber, blue = (113, 231, 94), (42, 207, 255), (255, 185, 75)
    if candidate is not None:
        corners = np.rint(candidate["corners"]*scale).astype(np.int32)
        cv2.polylines(canvas, [corners], True, blue, stroke, cv2.LINE_AA)
        for point in corners:
            cv2.circle(canvas, tuple(point), stroke+3, blue, -1, cv2.LINE_AA)
    if lines:
        for side in ("left", "right"):
            line = lines[side]
            points = [[line["a"]*y + line["b"], y] for y in (line["y_min"], line["y_max"])]
            cv2.polylines(canvas, [np.rint(points*scale).astype(np.int32)], False,
                          green, stroke, cv2.LINE_AA)
        y = round(row["reference_y"]*scale[1])
        left, center, right = (round(row[k]*scale[0]) for k in ("left_x", "center_x", "right_x"))
        cv2.line(canvas, (left, y), (right, y), amber, stroke)
        cv2.circle(canvas, (center, y), stroke+4, amber, -1)
    factor = min(2., width/740)
    bar = round(54*factor)
    canvas = cv2.copyMakeBorder(canvas, bar, bar, 0, 0, cv2.BORDER_CONSTANT, value=(37, 28, 20))
    def caption(text: str, x: int, y: int, color: tuple) -> None:
        cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .62*factor,
                    color, max(1, round(factor)), cv2.LINE_AA)
    white = (245, 242, 235)
    caption(method + ("   /   candidate" if candidate else "   /   no candidate"),
            12, round(.65*bar), blue if candidate else white)
    caption(label, width//2, round(.65*bar), white)
    status = "Edges accepted" if lines else row["geometry_status"]
    caption(status, 12, height+round(1.65*bar), green if lines else white)
    caption(f"Offset {row['normalized_error']:+.3f}" if lines else "No offset",
            width//2, height+round(1.65*bar), amber)
    return canvas
