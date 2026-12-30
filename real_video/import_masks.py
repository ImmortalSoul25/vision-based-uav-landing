"""13.2J. Source-specific adapters for partial semantic labels."""

from collections import Counter, defaultdict
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from real_video.dataset import digest
from real_video.segmentation import CLASSES, STILLS


def coco_entries(path: Path):
    """Join by image ID within one export split, including missing and orphaned records."""
    doc = json.loads(path.read_bytes())
    def index(items):
        result = {i["id"]: i for i in items}
        if len(result) != len(items):
            raise ValueError(f"Repeated ID in {path}")
        return result

    images = index(doc["images"])
    categories = index(doc["categories"])
    annotations = defaultdict(list)
    for ann in index(doc["annotations"]).values():
        if ann["image_id"] not in images or ann["category_id"] not in categories:
            raise ValueError(f"Broken annotation reference in {path}")
        name = categories[ann["category_id"]]["name"]
        annotations[ann["image_id"]].append((name, ann))

    names = set()
    for key, item in images.items():
        name = item["file_name"]
        if (not name or "/" in name or "\\" in name or ":" in name or name in (".", "..")
                or name.casefold() in names):
            raise ValueError(f"Invalid or repeated filename in {path}")
        names.add(name.casefold())
        yield path.parent/name, item, annotations[key]
    for file in sorted(path.parent.iterdir()):
        if file.suffix.lower() in STILLS and file.name.casefold() not in names:
            yield file, None, []


def polygon_mask(shape: tuple, parts: list, *, allow_empty=False) -> np.ndarray:
    """COCO vertices are continuous image coordinates. Test pixel centres by scanline."""
    h, w = shape
    if not isinstance(parts, list) or not parts:
        raise ValueError("Expected COCO polygon segmentation, not RLE or boxes")
    mask = np.zeros(shape, np.uint8)
    for vertices in parts:
        p = np.asarray(vertices, dtype=float)
        if p.ndim != 1 or p.size < 6 or p.size % 2:
            raise ValueError("Malformed polygon")
        p = p.reshape(-1, 2)
        if not np.isfinite(p).all() or (p < 0).any() or (p > [w, h]).any():
            raise ValueError("Out-of-bounds polygon")
        if not cv2.contourArea(p.astype(np.float32)):
            raise ValueError("Degenerate polygon")
        # Half-open edges avoid counting shared vertices twice. Pair sorted crossings.
        crossings = defaultdict(list)
        for a, b in zip(p, np.roll(p, -1, axis=0)):
            if b[1] < a[1]:
                a, b = b, a
            start, end = np.ceil(np.array([a[1], b[1]])-.5).astype(int)
            if start == end:
                continue
            slope = (b[0]-a[0])/(b[1]-a[1])
            for y in range(start, end):
                crossings[y].append(a[0]+(y+.5-a[1])*slope)
        for y, xs in crossings.items():
            if len(xs) % 2:
                raise ValueError("Unpaired polygon crossings")
            edges = np.ceil(np.sort(xs)-.5).astype(int)
            for left, right in zip(edges[::2], edges[1::2]):
                mask[y, left:right] = 1
    if not allow_empty and not mask.any():
        raise ValueError("No covered pixels")
    return mask


def convert_coco(shape: tuple, annotations: list, kind: str, row: dict):
    """Only supplied positive regions are supervised. All other pixels stay unknown."""
    mask = np.full(shape, 255, np.uint8)
    classes = Counter()
    target_count = 0
    exclusions = []
    for name, ann in annotations:
        classes[name] += 1
        if kind == "marked_airport":
            if name in set("0123456789LCR"):
                continue
            if name == "Aircraft":
                x, y, w, h = map(float, ann["bbox"])
                if not np.isfinite([x, y, w, h]).all() or min(w, h) <= 0:
                    raise ValueError("Invalid aircraft box")
                exclusions.append((slice(max(0, int(y)), max(0, int(np.ceil(y+h)))),
                                   slice(max(0, int(x)), max(0, int(np.ceil(x+w))))))
                continue
            if name == "Runway" and not ann.get("segmentation"):
                row["flags"].append("box_only_runway")
                continue
        if ann.get("iscrowd"):
            raise ValueError("Crowd annotation requires review")
        if kind == "track" and name == "dividingLine":
            # Paint inside ground is already included. Lines cannot define an exterior.
            continue
        if kind == "road" and name in ("Road", "road", "Road2", "Roa2"):
            code = 2
            if name in ("Roa2", "Road2"):
                row["flags"].append("road_alias")
        elif (kind, name) in (("track", "ground"), ("runway", "runway"), ("runway", "Runway"),
                              ("marked_airport", "Runway")):
            code = 1
        else:
            raise ValueError(f"Unmapped class {name}")
        region = polygon_mask(shape, ann.get("segmentation"), allow_empty=True)
        if not region.any():
            row["flags"].append("subpixel_instance")
            continue
        mask[region != 0] = code
        target_count += 1
    row.update(source_classes=dict(classes), instances=target_count)
    if exclusions:
        row["flags"].append("aircraft_box_ignored")
        for box in exclusions:
            mask[box] = 255
        if not np.any(mask == 1):
            return None
    if not target_count:
        row["flags"].append("missing_ground" if kind == "track" else "empty_annotation")
        return None
    if target_count > 1:
        row["flags"].append("multiple_instances")
    return mask


def read_key(path: Path | None) -> dict | None:
    """Only an explicit sourced RGB legend with a permission reference unlocks PNG conversion."""
    if path is None:
        return None
    doc = json.loads(path.read_bytes())
    if not all(isinstance(doc.get(k), str) and doc[k].strip() for k in ("source", "permission")):
        raise ValueError("Provide source and permission references")
    mapping = doc["rgb"]
    if (not isinstance(mapping, dict) or not mapping
            or any(len(k) != 6 or set(k.lower()) - set("0123456789abcdef") for k in mapping)
            or len({k.lower() for k in mapping}) != len(mapping)
            or any(type(i) is not int or i not in CLASSES for i in mapping.values())):
        raise ValueError("Invalid class ID")
    return dict(**doc, sha256=digest(path))


def convert_png(path: Path, shape: tuple, key: dict | None, row: dict):
    """Read indexed or RGB PNG by colour. Never use palette indices as project IDs."""
    row["label_sha256"] = digest(path)
    with Image.open(path) as im:
        if im.format != "PNG" or im.size[::-1] != shape or im.mode not in ("P", "RGB", "L"):
            raise ValueError("Mask format or dimensions mismatch")
        if "transparency" in im.info:
            raise ValueError("Transparent label needs a visibility policy")
        if im.mode == "P":
            values = np.asarray(im)
            palette = np.asarray(im.getpalette(), np.uint8).reshape(-1, 3)
            counts = np.bincount(values.ravel())
            if len(counts) > len(palette):
                raise ValueError("Missing palette entries")
            colors = [tuple(map(int, c)) for c in palette[:len(counts)]]
        else:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint32)
            packed = rgb[:, :, 0]*65536 + rgb[:, :, 1]*256 + rgb[:, :, 2]
            unique, values, counts = np.unique(packed, return_counts=True, return_inverse=True)
            values = values.reshape(shape)
            colors = [(int(v)>>16, (int(v)>>8)&255, int(v)&255) for v in unique]
    hist = Counter()
    for c, n in zip(colors, counts):
        if n:
            hist["%02x%02x%02x" % c] += int(n)
    row["rgb_pixels"] = dict(hist)
    row["red_pct"] = round(100*hist["800000"]/sum(hist.values()), 5)
    if key is None:
        row["flags"].append("unconfirmed_png_key")
        return None, np.array(colors, np.uint8)[values][:, :, ::-1]
    mapping = {k.lower(): v for k, v in key["rgb"].items()}
    if not set(hist).issubset(mapping):
        raise ValueError("Unmapped RGB colour")
    lookup = np.array([mapping.get("%02x%02x%02x" % c, 255) for c in colors], np.uint8)
    return lookup[values], None


def scale_bin(percent: float) -> str:
    """Mask footprint is an image-space proxy only."""
    for upper, name in [(1, "tiny"), (5, "small"), (20, "medium")]:
        if percent < upper:
            return name if percent else "none"
    return "large"


def geometry(mask: np.ndarray, code: int) -> dict:
    """Normalized fit residual for rows where both mask edges are inside the frame."""
    h, w = mask.shape
    region = mask == code
    rows = np.flatnonzero(region.sum(1) >= max(3, w*.02))
    info = dict(shared_rows=0, edge_shape="insufficient")
    if len(rows):
        left = region[rows].argmax(1)
        right = w-1-region[rows, ::-1].argmax(1)
        valid = (left > 0) & (right < w-1)
        y = rows[valid]
        info["shared_rows"] = len(y)
        if len(y) >= max(5, h*.05):
            design = np.column_stack([y, np.ones(len(y))])
            x = np.column_stack([left[valid], right[valid]])
            fit = np.linalg.lstsq(design, x, rcond=None)[0]
            error = float(np.abs(design@fit-x).mean()/w)
            gap = float(1-region[y].sum()/np.sum(x[:, 1]-x[:, 0]+1))
            straight = error <= .022 and gap < .02 and fit[0, 0] < 0 < fit[0, 1]
            info.update(edge_mae=round(error, 6), interior_gap=round(gap, 6),
                        edge_shape="straight_candidate" if straight else "complex")
    return info
