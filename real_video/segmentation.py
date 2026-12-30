"""13.2I. Versioned polygon labels and native-resolution semantic masks."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
from PIL import Image, ImageOps

from real_video.annotations import LABELS, validate_polygon
from real_video.dataset import digest
from real_video.video_reader import Frame, VideoReader

ROOT = LABELS / "segmentation_v1"
PREFIX = 16  # Short Windows paths. Always verify the full digest in the label.
CLASSES = {0: "background", 1: "target", 2: "other_pavement", 3: "aircraft", 255: "ignore"}
# BGR. Pavement is painted before target so shared edges belong to the target.
COLORS = {0: (64, 64, 64), 1: (120, 225, 35), 2: (20, 170, 255),
          3: (255, 140, 60), 255: (170, 45, 195)}
STILLS = {".bmp", ".jpg", ".jpeg", ".png", ".webp", ".avif", ".tiff", ".tif"}
MOVIES = {".mp4", ".mov", ".mkv", ".avi", ".m4v"}


def sources(path: Path) -> list[Path]:
    """One movie or a stable list of stills. Never sweep dataset mask subfolders."""
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in STILLS)
        if not files:
            raise ValueError("No supported still images in folder")
        return files
    if not path.is_file() or path.suffix.lower() not in STILLS | MOVIES:
        raise ValueError("Expected a supported image, image directory or video")
    return [path]


def frames(path: Path):
    if path.suffix.lower() in MOVIES:
        with VideoReader(path) as reader:
            yield from reader
    else:
        # Pillow identifies the actual encoding even for AVIF files named .png.
        with Image.open(path) as raw:
            rgb = np.asarray(ImageOps.exif_transpose(raw).convert("RGB"))
        yield Frame(0, 0., "still", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def identity(sha: str, frame: Frame) -> dict:
    h, w = frame.image.shape[:2]
    return dict(version=1, sha256=sha, frame=frame.index, clock=frame.clock,
                timestamp_s=frame.seconds, width=w, height=h)


def blank(sha: str, frame: Frame) -> dict:
    return dict(**identity(sha, frame), status="draft", visibility="unknown", fill=255,
                polygons=[], copied_from=None, provenance="manual")


def check_polygon(points: list, width: int, height: int) -> None:
    """Reuse the 13.1 polygon simplicity and coordinate validator."""
    if not isinstance(points, list) or len(points) < 3:
        raise ValueError("Need at least three vertices")
    for pt in points:
        if (not isinstance(pt, list) or len(pt) != 2 or any(type(v) is not int for v in pt)
                or not (0 <= pt[0] < width and 0 <= pt[1] < height)):
            raise ValueError("Vertex outside image or not an integer pair")
    if len(set(map(tuple, points))) != len(points):
        raise ValueError("Duplicate vertex")
    validate_polygon(points)


def rasterize(doc: dict) -> np.ndarray:
    """Render integer pixel centres. Reject contradictions even when hidden by overlaps."""
    h, w = doc["height"], doc["width"]
    if type(h) is not int or type(w) is not int or min(h, w) < 1:
        raise ValueError("Invalid dimensions")
    state = doc["visibility"]
    if (doc["version"] != 1 or doc["status"] not in ("draft", "reviewed")
            or doc["provenance"] not in ("manual", "visual_draft", "copied")
            or state not in ("unknown", "visible", "absent")
            or type(doc["fill"]) is not int or doc["fill"] not in (0, 255)
            or not isinstance(doc["polygons"], list)):
        raise ValueError("Invalid label settings")
    origin = doc["copied_from"]
    if origin is not None and (type(origin) is not int or not 0 <= origin < doc["frame"]):
        raise ValueError("Invalid previous frame")
    groups = {i: [] for i in (0, 2, 1, 3, 255)}
    for polygon in doc["polygons"]:
        key = polygon["class_id"]
        if type(key) is not int or key not in CLASSES:
            raise ValueError("Unknown class")
        points = polygon["points"]
        check_polygon(points, w, h)
        groups[key].append(np.asarray(points, dtype=np.int32))
    if state == "absent" and groups[1]:
        raise ValueError("Absent target conflicts with target polygons")
    mask = np.full((h, w), doc["fill"], np.uint8)
    for key, polygons in groups.items():
        for pts in polygons:
            cv2.fillPoly(mask, [pts], key, lineType=cv2.LINE_8)
    if state == "visible" and not (mask == 1).any():
        raise ValueError("Visible target needs at least one visible target pixel")
    if doc["status"] == "reviewed" and (state == "unknown" or np.all(mask == 255)):
        raise ValueError("Set visibility and label at least one pixel before review")
    return mask


def overlay(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    palette = np.zeros((256, 3), np.uint8)
    for key, color in COLORS.items():
        palette[key] = color
    return cv2.addWeighted(image, .57, palette[mask], .43, 0)


class Label:
    """One local file per source digest and frame. Refuse stale writes."""

    def __init__(self, sha: str, frame: Frame, root: Path = ROOT):
        if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            raise ValueError("Invalid source hash")
        self.path = root / sha[:PREFIX] / f"{frame.index:08}.json"
        self.key = identity(sha, frame)
        self.original = self.path.read_bytes() if self.path.exists() else None
        self.doc = json.loads(self.original) if self.original is not None else blank(sha, frame)
        self.verify(self.doc)

    def verify(self, doc: dict) -> np.ndarray:
        if any(doc.get(k) != v for k, v in self.key.items()):
            raise ValueError("Source, frame, dimensions or timestamp mismatch")
        return rasterize(doc)

    def save(self, doc: dict) -> None:
        self.verify(doc)
        data = json.dumps(doc, indent=2, allow_nan=False).encode()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.original != (self.path.read_bytes() if self.path.exists() else None):
            raise ValueError("Label changed on disk. Reopen before saving")
        with NamedTemporaryFile(dir=self.path.parent, delete=False) as temp:
            temp.write(data)
        Path(temp.name).replace(self.path)
        self.doc, self.original = deepcopy(doc), data


def export(source: Path, output: Path, drafts: bool = False, root: Path = ROOT) -> None:
    """Produce lossless class and binary masks with a completion manifest."""
    files = sources(source)
    output.mkdir(parents=True, exist_ok=False)
    items = []
    seen = set()
    for path in files:
        sha = digest(path)
        if sha in seen:
            continue
        seen.add(sha)
        pending = set()
        for p in (root/sha[:PREFIX]).glob("*.json"):
            if not p.stem.isdecimal() or p.stem != f"{int(p.stem):08}":
                raise ValueError(f"Unexpected label filename {p.name}")
            pending.add(int(p.stem))
        if not pending:
            continue
        for frame in frames(path):
            if frame.index not in pending:
                continue
            pending.remove(frame.index)
            label = Label(sha, frame, root)
            doc = label.doc
            if drafts or doc["status"] == "reviewed":
                mask = label.verify(doc)
                binary = np.where(mask == 255, 255, mask == 1).astype(np.uint8)
                stem = f"{sha[:PREFIX]}_{frame.index:08}"
                for kind, array in (("classes", mask), ("binary", binary),
                                    ("preview", overlay(frame.image, mask))):
                    target = output / f"{stem}_{kind}.png"
                    if not cv2.imwrite(str(target), array):
                        raise OSError(f"Cannot save {target}")
                    if kind != "preview" and not np.array_equal(cv2.imread(str(target), -1), array):
                        raise OSError(f"Mask readback mismatch {target}")
                items.append(dict(**doc, source=path.name, stem=stem,
                                  pixels={str(k): int((mask == k).sum()) for k in CLASSES}))
            if not pending:
                break
        if pending:
            raise ValueError(f"Missing labeled frames {pending}")
        if digest(path) != sha:
            raise ValueError("Source changed during export")
    if not items:
        raise ValueError("No eligible labels for these sources. Check hashes and draft status")
    (output/"manifest.json").write_text(json.dumps(dict(version=1, classes=CLASSES,
        include_drafts=drafts, items=items), indent=2), encoding="utf-8")
    print(f"Verified {len(items)} mask pairs in {output}")
