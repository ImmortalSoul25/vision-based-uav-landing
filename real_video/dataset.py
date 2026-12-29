"""Local-only video registry with source identity and flight-level partitions."""

import hashlib
import json
from pathlib import Path
import re

from real_video.video_reader import inspect_video

REGISTRY = Path("data/real/metadata")
SPLITS = ("development", "holdout")


def identifier(value: str) -> str:
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", value) or Path(value).is_reserved():
        raise ValueError("Use a non-reserved lowercase ID with letters, digits, _ or -")
    return value


def digest(path: Path) -> str:
    hashed = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            hashed.update(chunk)
    return hashed.hexdigest()


def register(path: Path, clip: str, flight: str, *, source: str, split: str = "development",
             surface: str = "unknown", notes: str = "", registry: Path = REGISTRY) -> dict:
    """Keep raw footage in place. Never assume known calibration or runway dimensions."""
    target = registry / (identifier(clip) + ".json")
    identifier(flight)
    if source not in ("recorded", "synthetic") or split not in SPLITS or not surface.strip():
        raise ValueError("Invalid source, split or surface")
    if target.exists():
        raise FileExistsError(target)
    path = path.resolve(strict=True)
    fingerprint = digest(path)
    for file in registry.glob("*.json"):
        other = json.loads(file.read_text(encoding="utf-8"))
        if other["sha256"] == fingerprint:
            raise ValueError(f"Already registered as {other['clip']}")
        if other["flight"] == flight and other["split"] != split:
            raise ValueError("Keep clips from a flight in the same partition")
    record = dict(clip=clip, flight=flight, source=source, split=split, surface=surface,
                  notes=notes, path=str(path), sha256=fingerprint, mode="image_geometry",
                  video=inspect_video(path))
    registry.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2)
    return record


def load(clip: str, registry: Path = REGISTRY) -> dict:
    record = json.loads((registry / (identifier(clip)+".json")).read_text(encoding="utf-8"))
    if record["clip"] != clip or digest(Path(record["path"])) != record["sha256"]:
        raise ValueError("Registered source changed")
    return record
