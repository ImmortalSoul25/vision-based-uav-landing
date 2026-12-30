"""Validated, source-bound image annotations. Coordinates are original pixel centers."""

import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

from real_video.dataset import identifier
from real_video.video_reader import Frame

LABELS = Path("data/real/annotations")
TOOLS = ("left", "right", "threshold", "polygon", "corners")
VISIBILITY = ("partial", "full", "absent", "uncertain")


def new_label(frame: Frame) -> dict:
    """An unlabeled frame is never implicitly a negative example."""
    return dict(frame=frame.index, timestamp_s=frame.seconds, clock=frame.clock,
                visibility="uncertain", threshold_visible=None, provenance="manual",
                **{name: [] for name in TOOLS})


def _intersects(a, b, c, d):
    def turn(p, q, r):
        return (q[0]-p[0])*(r[1]-p[1]) - (q[1]-p[1])*(r[0]-p[0])
    for k in (0, 1):
        if max(min(a[k], b[k]), min(c[k], d[k])) > min(max(a[k], b[k]), max(c[k], d[k])):
            return False
    return turn(a, b, c)*turn(a, b, d) <= 0 and turn(c, d, a)*turn(c, d, b) <= 0


def validate(label: dict, video: dict) -> None:
    """Reject conflicting visibility, incomplete strokes and invalid polygons."""
    i = label["frame"]
    if type(i) is not int or not 0 <= i < video["frames"]:
        raise ValueError("Invalid frame index")
    t = label["timestamp_s"]
    if not math.isfinite(t) or not 0 <= t <= video["last_timestamp_s"] + 1e-6:
        raise ValueError("Invalid timestamp")
    if label["clock"] not in ("decoder", "nominal_fps") or not label["provenance"]:
        raise ValueError("Missing annotation provenance")
    visibility, threshold = label["visibility"], label["threshold_visible"]
    if visibility not in VISIBILITY or (threshold is not None and type(threshold) is not bool):
        raise ValueError("Invalid visibility")
    if visibility == "absent" and (any(label[k] for k in TOOLS) or threshold is not False):
        raise ValueError("Absent surface requires empty features and no threshold")
    if label["threshold"] and threshold is not True:
        raise ValueError("Threshold line requires a visible threshold")
    for name in TOOLS:
        pts = label[name]
        if not isinstance(pts, list):
            raise ValueError("Expected a point list")
        for point in pts:
            if (not isinstance(point, list) or len(point) != 2 or
                    any(type(v) is not int for v in point) or not
                    (0 <= point[0] < video["width"] and 0 <= point[1] < video["height"])):
                raise ValueError(f"Invalid {name} point")
        if len(set(map(tuple, pts))) != len(pts):
            raise ValueError(f"Duplicate {name} point")
        if name in ("left", "right") and len(pts) == 1:
            raise ValueError("Edges require two or more points")
    if len(label["threshold"]) not in (0, 2) or len(label["corners"]) > 4:
        raise ValueError("Use two threshold endpoints and at most four corners")
    validate_polygon(label["polygon"])


def validate_polygon(poly: list) -> None:
    """Check polygon shape after validating individual vertices. Empty means missing."""
    if poly:
        edges = list(zip(poly, poly[1:] + poly[:1]))
        if len(poly) < 3 or not sum(a[0]*b[1]-a[1]*b[0] for a, b in edges):
            raise ValueError("Polygon needs at least three non-collinear vertices")
        for j, (a, b) in enumerate(edges):
            for c, d in edges[j+1:]:
                if b != c and d != a and _intersects(a, b, c, d):
                    raise ValueError("Self-intersecting polygon")


class Annotations:
    """One JSON file per clip. Save by atomic replacement after validation."""

    def __init__(self, record: dict, target: str, folder: Path = LABELS):
        self.path = folder / (identifier(record["clip"])+".json")
        self.video = record["video"]
        self.header = dict(version=1, clip=record["clip"], sha256=record["sha256"],
                           width=self.video["width"], height=self.video["height"], target=target)
        self.labels = {}
        self.original = self.path.read_bytes() if self.path.exists() else None
        if self.original is not None:
            doc = json.loads(self.original)
            if any(doc.get(k) != v for k, v in self.header.items()):
                raise ValueError("Annotation source or target mismatch")
            for item in doc["labels"]:
                validate(item, self.video)
                if item["frame"] in self.labels:
                    raise ValueError("Duplicate keyframe")
                self.labels[item["frame"]] = item

    def save(self, label: dict, frame: Frame) -> None:
        validate(label, self.video)
        if (label["frame"] != frame.index or label["clock"] != frame.clock or
                abs(label["timestamp_s"]-frame.seconds) > 1e-6):
            raise ValueError("Label and decoded frame disagree")
        self.write({**self.labels, frame.index: label})

    def write(self, labels: dict) -> None:
        """Validate a batch before writing. Reject stale editor sessions."""
        items = []
        for index, item in sorted(labels.items()):
            validate(item, self.video)
            if index != item["frame"] or (items and items[-1]["timestamp_s"] >= item["timestamp_s"]):
                raise ValueError("Invalid frame order")
            items.append(item)
        data = json.dumps(dict(self.header, labels=items), indent=2, allow_nan=False).encode()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        current = self.path.read_bytes() if self.path.exists() else None
        if self.original != current:
            raise ValueError("File changed on disk. Reopen the editor")
        with NamedTemporaryFile(dir=self.path.parent, delete=False) as temp:
            temp.write(data)
        Path(temp.name).replace(self.path)
        self.original = data
        self.labels = {item["frame"]: item for item in json.loads(data)["labels"]}
