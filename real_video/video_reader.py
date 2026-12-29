"""Stream full-resolution BGR frames with explicit timestamp provenance."""

import csv
from dataclasses import dataclass
import math
import warnings
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Frame:
    index: int
    seconds: float
    clock: str
    image: np.ndarray


class VideoReader:
    """Single-pass decoder. Use as a context manager to release on early exit."""

    def __init__(self, path: Path):
        if not path.is_file():
            raise FileNotFoundError(path)
        self.capture = cv2.VideoCapture(str(path))
        fps = self.capture.get(cv2.CAP_PROP_FPS)
        if not self.capture.isOpened() or not math.isfinite(fps) or fps <= 0:
            self.capture.release()
            raise ValueError(f"Cannot decode video or determine nominal FPS for {path}")
        self.fps = fps
        count = self.capture.get(cv2.CAP_PROP_FRAME_COUNT)
        self.declared = round(count) if math.isfinite(count) and count > 0 else None
        self.started = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.capture.release()

    def __iter__(self):
        if self.started:
            raise RuntimeError("Reopen the video to start another pass")
        self.started = True
        last = None
        origin = None
        fallback = False
        shape = None
        index = 0
        while True:
            ok, image = self.capture.read()
            if not ok:
                if not index:
                    raise ValueError("No decodable frames")
                return
            if shape is None:
                shape = image.shape
            if image.shape != shape or image.ndim != 3 or image.shape[2] != 3:
                raise ValueError(f"Frame format changed at frame {index}")
            raw = self.capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if origin is None:
                origin = raw
            seconds = raw - origin
            if not math.isfinite(seconds) or raw < 0 or (last is not None and seconds <= last):
                fallback = True
            if fallback:
                seconds = 0. if last is None else last + 1/self.fps
            yield Frame(index, seconds, "nominal_fps" if fallback else "decoder", image)
            last = seconds
            index += 1


def inspect_video(path: Path, extract: Path | None = None, stride: int = 1) -> dict:
    """Count actual decoded frames. Optional lossless extraction uses zero-based indices."""
    if stride < 1:
        raise ValueError("Stride must be positive")
    if extract is not None:
        extract.mkdir(parents=True, exist_ok=True)
    fallback = 0
    extracted = []
    with VideoReader(path) as reader:
        for frame in reader:
            fallback += frame.clock == "nominal_fps"
            if extract is not None and frame.index % stride == 0:
                target = extract / f"frame_{frame.index:07d}.png"
                if not cv2.imwrite(str(target), frame.image):
                    raise OSError(target)
                extracted.append((target.name, frame.index, frame.seconds, frame.clock))
        h, w = frame.image.shape[:2]
        if reader.declared is not None and reader.declared != frame.index+1:
            warnings.warn("Decoded count differs from container. Check for incomplete media.")
        if extract is not None:
            with (extract / "timestamps.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("filename", "frame", "timestamp_s", "clock"))
                writer.writerows(extracted)
        return dict(width=w, height=h, fps=reader.fps, frames=frame.index+1,
                    declared_frames=reader.declared, last_timestamp_s=frame.seconds,
                    fallback_frames=fallback)
