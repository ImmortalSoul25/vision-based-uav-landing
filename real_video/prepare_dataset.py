"""13.2J. Build a local, non-training dataset snapshot from unmodified sources."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
from PIL import Image

from real_video.dataset import digest
from real_video.import_masks import coco_entries, convert_coco, convert_png, geometry, read_key, scale_bin
from real_video.segmentation import (CLASSES, MOVIES, PREFIX, STILLS, Label, frames, overlay)
from real_video.video_reader import VideoReader

KINDS = {"airport_runways_01": "runway", "airport_runways_02": "palette",
         "airport_runways_03": "marked_airport",
         "athletic_tracks_01": "track", "roads_01": "road", "roads_02": "road"}


def registry(root: Path) -> dict:
    """Snapshot local declarations and annotation checksums, including missing metadata."""
    result = {}
    for folder in sorted((root/"incoming").iterdir()):
        if not folder.is_dir():
            continue
        if folder.name not in KINDS:
            raise ValueError(f"Unconfigured dataset {folder.name}")
        docs = list(folder.glob("README*.txt")) + list(folder.glob("*/*.json"))
        notes = folder/"README.dataset.txt"
        lines = notes.read_text(encoding="utf-8-sig").splitlines() if notes.exists() else []
        result[folder.name] = dict(kind=KINDS[folder.name],
            source=next((s for s in lines if s.startswith("https://")), "unknown"),
            license=next((s[8:].strip() for s in lines if s.startswith("License:")), "unknown"),
            documents={p.relative_to(root).as_posix(): digest(p) for p in sorted(docs)})
    for name in ("videos", "images"):
        result[name] = dict(kind="local", source="local", license="unverified")
    return result


def jobs(root: Path, sources: dict):
    for dataset, source in sources.items():
        kind = source["kind"]
        if kind == "local":
            continue
        folder = root/"incoming"/dataset
        if kind == "palette":
            images = {p.name for p in (folder/"Images").glob("*.png")}
            labels = {p.name for p in (folder/"Labels").glob("*.png")}
            if not images or not labels:
                raise ValueError("Expected Images and Labels PNG folders")
            for name in sorted(images | labels):
                yield dataset, "unsplit", folder/"Images"/name, None, folder/"Labels"/name
        else:
            files = sorted(folder.glob("*/_annotations.coco.json"))
            if not files:
                raise ValueError(f"No COCO splits for {dataset}")
            for f in files:
                for p, meta, annotations in coco_entries(f):
                    yield dataset, f.parent.name, p, meta, annotations
    for p in sorted((root/"images").glob("*")):
        if p.is_file() and p.suffix.lower() in STILLS:
            yield "images", "local", p, None, None


def new_row(root, dataset, split, path, index):
    stem = path.name.split(".rf.")[0]
    sequence = None
    if dataset == "athletic_tracks_01" and "_frame" in stem:
        sequence = stem.split("_frame")[0]
    if dataset == "airport_runways_02":
        sequence = stem.split("_")[0]
    return dict(id=index, dataset=dataset, split=split, source=path.relative_to(root).as_posix(),
                family=dataset+"/"+stem, sequence=dataset+"/"+sequence if sequence else None,
                flags=[], status="unlabeled", training_ready=False)


def checked_write(path: Path, image: np.ndarray):
    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
        raise OSError(f"Cannot write {path}")
    if not np.array_equal(image, cv2.imread(str(path), -1)):
        raise OSError(f"Readback mismatch {path}")


def record_image(out, row, image, mask=None, raw=None):
    """Store small visual checks and native ID maps. No negative labels from empty inputs."""
    height, width = image.shape[:2]
    row.update(width=width, height=height)
    size = (256, max(1, round(256*height/width)))
    view = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    row["dhash"] = np.packbits(small[:, 1:] > small[:, :-1]).tobytes().hex()
    row["_gray"] = cv2.resize(gray, (32, 24), interpolation=cv2.INTER_AREA)
    stem = f"{row['id']:06d}"
    if mask is not None:
        if mask.shape != (height, width) or mask.dtype != np.uint8:
            raise ValueError("Incorrect mask layout")
        counts = np.bincount(mask.ravel(), minlength=256)
        if not set(np.flatnonzero(counts)).issubset(CLASSES) or counts[255] == mask.size:
            raise ValueError("Invalid or entirely ignored mask")
        row["pixels"] = {str(k): int(counts[k]) for k in CLASSES}
        area = 100*counts[1]/mask.size
        row.update(target_pct=round(area, 5), scale=scale_bin(area),
                   **geometry(mask, 2 if not counts[1] and counts[2] else 1))
        if counts[1]:
            borders = [mask[0], mask[-1], mask[:, 0], mask[:, -1]]
            row["touches_border"] = any(np.any(edge == 1) for edge in borders)
        binary = np.where(mask == 255, 255, mask == 1).astype(np.uint8)
        for name, array in (("classes", mask), ("binary", binary)):
            rel = f"{name}/{stem}.png"
            checked_write(out/rel, array)
            row[name] = rel
        row["mask_sha256"] = digest(out/row["classes"])
        other = overlay(view, cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST))
    elif raw is not None:
        layer = cv2.resize(raw, size, interpolation=cv2.INTER_NEAREST)
        other = cv2.addWeighted(view, .65, layer, .9, 0)
    else:
        other = view
    row["preview"] = f"preview/{stem}.jpg"
    if not cv2.imwrite(str(out/row["preview"]), np.hstack((view, other))):
        raise OSError("Preview write failed")


def existing_label(root, row, frame):
    label = Label(row["sha256"], frame, root/"annotations/segmentation_v1")
    if label.original is None:
        return None
    row.update(status=label.doc["status"], visibility=label.doc["visibility"],
               provenance=label.doc["provenance"], annotation=digest(label.path))
    return label.verify(label.doc)


def prepare_image(task, root, out, key, shortlist):
    index, (dataset, split, path, meta, data) = task
    row = new_row(root, dataset, split, path, index)
    if not path.is_file():
        row.update(status="missing", flags=["missing_image"])
        return row
    sha = row["sha256"] = digest(path)
    kind = KINDS.get(dataset)
    row["selection"] = shortlist.get((dataset, split, path.name, sha), "")
    mask = raw = None
    try:
        if kind is None:
            frame = next(frames(path))
            image = frame.image
            mask = existing_label(root, row, frame)
        else:
            # COCO coordinates refer to the encoded raster, without EXIF rotation.
            with Image.open(path) as source:
                image = cv2.cvtColor(np.asarray(source.convert("RGB")), cv2.COLOR_RGB2BGR)
            if kind == "palette":
                row["label"] = data.relative_to(root).as_posix()
                if not data.is_file():
                    raise ValueError("Missing PNG label")
                mask, raw = convert_png(data, image.shape[:2], key, row)
                if key is None:
                    row["status"] = "quarantined"
            else:
                if meta is None or (meta["height"], meta["width"]) != image.shape[:2]:
                    raise ValueError("Orphan or image dimensions mismatch")
                row["source_id"] = meta["id"]
                mask = convert_coco(image.shape[:2], data, kind, row)
            if mask is not None:
                row["status"] = "imported"
            if kind == "track" and not row["selection"]:
                row["flags"].append("bend_or_unchecked")
            if kind == "road":
                # Road geometry is evidence for review, never a target decision.
                row.update(role="road_pending", status="unlabeled")
                if mask is not None:
                    row.update(geometry(mask, 2))
                    raw = np.zeros_like(image)
                    raw[mask == 2] = (0, 165, 255)
                mask = None
                frame = next(frames(path))
                reviewed = existing_label(root, row, frame)
                if reviewed is not None and row["status"] == "reviewed":
                    image, mask = frame.image, reviewed
                    row["role"] = "road_reviewed"
                else:
                    row["status"] = "unlabeled"
                    row["flags"].append("road_review_required")
    except (ValueError, TypeError, KeyError, cv2.error, Image.DecompressionBombError, OSError) as exc:
        row.update(status="invalid", error=str(exc))
        return row
    if mask is not None and np.all(mask == 255):
        row.update(status="invalid", error="Entirely ignored mask")
        return row
    record_image(out, row, image, mask, raw)
    return row


def select_video(path, root, out, rows, interval, metadata):
    """Sample by decoder time and scene change. Retain labeled, first and last frames."""
    sha = digest(path)
    saved = {int(p.stem) for p in (root/"annotations/segmentation_v1"/sha[:PREFIX]).glob("*.json")}
    rec = metadata.get(sha, {})
    clip = rec.get("clip", path.stem)
    info = dict(sha256=sha, path=path.relative_to(root).as_posix(), clip=clip,
                flight=rec.get("flight", "unknown_"+clip), split=rec.get("split", "local"),
                surface=rec.get("surface", "unknown"), selected=0)
    if rec and not Path(rec["path"]).exists():
        info["stale_registry_path"] = True

    def emit(f, reason):
        row = new_row(root, "videos", info["split"], path, len(rows))
        row.update(frame=f.index, timestamp_s=f.seconds, clock=f.clock, sha256=sha,
                   sequence="flight/"+info["flight"], selection=reason,
                   family=f"video/{sha}/{f.index}", clip=clip)
        mask = existing_label(root, row, f) if f.index in saved else None
        saved.discard(f.index)
        record_image(out, row, f.image, mask)
        row["extracted"] = f"frames/{row['id']:06d}.png"
        checked_write(out/row["extracted"], f.image)
        rows.append(row)
        info["selected"] += 1

    previous = None
    due = 0.
    last = None
    with VideoReader(path) as reader:
        for f in reader:
            if f.seconds < due and f.index not in saved:
                continue
            view = cv2.cvtColor(cv2.resize(f.image, (64, 36), interpolation=cv2.INTER_AREA),
                                cv2.COLOR_BGR2GRAY)
            due = f.seconds + interval - 1e-6
            reason = "label" if f.index in saved else "first" if previous is None else "change"
            if reason == "change" and np.mean(cv2.absdiff(view, previous)) < 8:
                if f.seconds-last.seconds < 4*interval:
                    continue
                reason = "spacing"
            emit(f, reason)
            previous, last = view, f
        if f.index != last.index:
            emit(f, "last")
        if saved or (reader.declared is not None and reader.declared != f.index+1):
            raise ValueError(f"Incomplete video or missing labels: {path}")
        info.update(frames=f.index+1, fps=reader.fps, last_timestamp=f.seconds)
    if digest(path) != sha:
        raise ValueError("Source changed during decoding")
    return info


def repair_paths(root: Path):
    """Repair only missing registered paths with one byte-identical local recording."""
    found = video_paths_by_hash(root)
    for path in (root/"metadata").glob("*.json"):
        before = path.read_bytes()
        record = json.loads(before)
        if record["source"] != "recorded" or Path(record["path"]).exists():
            continue
        matches = found.get(record["sha256"], [])
        if len(matches) != 1:
            raise ValueError(f"No unique hash match for {path}")
        record["path"] = str(matches[0].resolve())
        if path.read_bytes() != before:
            raise ValueError("Registry changed on disk")
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            tmp.write(json.dumps(record, indent=2).encode())
        Path(tmp.name).replace(path)
        print("Repaired", record["clip"], flush=True)


def video_paths_by_hash(root):
    found = {}
    for p in (root/"videos").glob("*"):
        if p.suffix.lower() in MOVIES:
            found.setdefault(digest(p), []).append(p)
    return found


def prepare(root: Path, output: Path, interval=1., workers=4, palette=None, shortlist=None):
    from real_video.dataset_review import finish

    if workers < 1 or not math.isfinite(interval) or interval <= 0:
        raise ValueError("Workers and interval must be positive")
    lookup = {}
    if shortlist:
        with shortlist.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                lookup[r["dataset"], r["split"], Path(r["path"]).name, r["sha256"]] = r["review"]
    key = read_key(palette)
    sources = registry(root)
    output.mkdir(parents=True, exist_ok=False)
    for sub in ("classes", "binary", "preview", "frames"):
        (output/sub).mkdir()
    rows = []
    with ThreadPoolExecutor(workers) as pool:
        tasks = enumerate(jobs(root, sources))
        for row in pool.map(lambda t: prepare_image(t, root, output, key, lookup), tasks):
            rows.append(row)
            if len(rows) % 500 == 0:
                print(len(rows), "source records", flush=True)
    videos = []
    metadata = {}
    for p in (root/"metadata").glob("*.json"):
        rec = json.loads(p.read_bytes())
        if rec["source"] == "recorded":
            metadata[rec["sha256"]] = rec
    for path in sorted((root/"videos").glob("*")):
        if path.suffix.lower() in MOVIES:
            info = select_video(path, root, output, rows, interval, metadata)
            videos.append(info)
            print(info["clip"], info["selected"], "frames selected", flush=True)
    if not rows:
        raise ValueError("No source records")
    finish(output, rows, dict(version=1, sources=sources, classes=CLASSES, videos=videos,
           interval_s=interval, palette=key, shortlist_sha256=digest(shortlist) if shortlist else None))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/real"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=1.)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--palette", type=Path)
    parser.add_argument("--shortlist", type=Path)
    parser.add_argument("--repair-paths", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.repair_paths:
        repair_paths(args.root)
    prepare(args.root, args.output, args.interval, args.workers, args.palette, args.shortlist)
