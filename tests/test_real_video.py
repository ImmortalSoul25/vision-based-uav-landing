"""Module 13.1A-D offline registration, decoding, perception and overlay checks."""

import csv
import json

import cv2
import numpy as np
import pytest

from real_video.dataset import identifier, load, register
from real_video.evaluate_video import evaluate, panels, photos
from real_video.video_reader import VideoReader, inspect_video
from real_video.visualizer import analyze


def movie(path, count=5):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10., (320, 180))
    assert writer.isOpened()
    try:
        for i in range(count):
            writer.write(np.full((180, 320, 3), 30*i, np.uint8))
    finally:
        writer.release()
    return path


@pytest.mark.parametrize("name", ["", "../clip", "two words", "bad/id", "con", "x"*65])
def test_id(name):
    with pytest.raises(ValueError):
        identifier(name)


def test_registry(tmp_path):
    path = movie(tmp_path / "a.mp4")
    folder = tmp_path / "registry"
    record = register(path, "clip1", "flight1", registry=folder, source="synthetic")
    assert record == load("clip1", folder)
    assert record["video"]["frames"] == 5
    with pytest.raises(FileExistsError):
        register(path, "clip1", "flight2", registry=folder, source="recorded")
    with pytest.raises(ValueError, match="Already"):
        register(path, "clip2", "flight2", registry=folder, source="recorded")
    with pytest.raises(ValueError, match="partition"):
        register(movie(tmp_path / "b.mp4", 2), "clip3", "flight1", registry=folder,
                 source="synthetic", split="holdout")
    path.write_bytes(b"replacement")
    with pytest.raises(ValueError, match="changed"):
        load("clip1", folder)


def test_decode_and_extract(tmp_path):
    path = movie(tmp_path / "test.mp4")
    folder = tmp_path / "frames"
    meta = inspect_video(path, folder, 2)
    assert meta["last_timestamp_s"] == pytest.approx(.4)
    assert meta["width"] == 320 and meta["height"] == 180
    with (folder / "timestamps.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [int(r["frame"]) for r in rows] == [0, 2, 4]
    assert all((folder / r["filename"]).exists() for r in rows)
    with pytest.raises(ValueError):
        inspect_video(path, stride=0)
    with VideoReader(path) as reader:
        assert len(list(reader)) == 5
        with pytest.raises(RuntimeError):
            list(reader)
    assert not reader.capture.isOpened()


def test_timestamp_fallback(tmp_path, monkeypatch):
    class Capture:
        i = -1

        def get(self, prop):
            if prop == cv2.CAP_PROP_FPS:
                return 10.
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return 4.
            return [100, 250, 250, 900][self.i]

        def read(self):
            self.i += 1
            return self.i < 4, np.zeros((20, 20, 3), np.uint8)

        def isOpened(self):
            return True

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", lambda path: Capture())
    path = tmp_path / "mock"
    path.touch()
    with VideoReader(path) as reader:
        frames = list(reader)
    assert [f.seconds for f in frames] == pytest.approx([0, .15, .25, .35])
    assert [f.clock for f in frames] == ["decoder", "decoder", "nominal_fps", "nominal_fps"]


def test_invalid_media(tmp_path):
    path = tmp_path / "missing.mp4"
    with pytest.raises(FileNotFoundError):
        inspect_video(path)
    path.write_bytes(b"not video")
    with pytest.raises(ValueError):
        inspect_video(path)
    with pytest.raises(ValueError):
        photos(tmp_path, tmp_path / "output")


@pytest.mark.parametrize("image", [None, np.zeros((0, 2, 3), np.uint8), np.zeros((30, 30)),
                                   np.zeros((30, 30, 3), float)])
def test_bad_frame(image):
    with pytest.raises(ValueError):
        analyze(image)


def test_paired_pixels_and_no_metric_pose(monkeypatch):
    from perception import hybrid_perception
    from simulation.surface_scene import Scene, SurfaceRenderer

    def forbidden(*args, **kwargs):
        pytest.fail("Uncalibrated video must not attempt metric pose")

    monkeypatch.setattr(hybrid_perception, "estimate_pose", forbidden)
    image, _, _ = SurfaceRenderer(Scene("track")).render(
        [-45, 0, -6], roll_deg=0, pitch_deg=-2, yaw_deg=0)
    original = image.copy()
    row, views = panels(image, "test")
    assert row["Contrast_candidate"] and not row["HSV_candidate"]
    assert row["mode"] in ("GEOMETRY_ONLY", "LOST")
    assert np.array_equal(original, image)
    assert np.array_equal(views["comparison"], np.hstack([views["hsv"], views["contrast"]]))


def test_video_roundtrip(tmp_path):
    record = register(movie(tmp_path / "a.mp4"), "test", "flight", registry=tmp_path / "meta",
                      source="synthetic")
    output = tmp_path / "review"
    data = evaluate(record, output)
    assert json.loads((output / "summary.json").read_text()) == data
    assert data["frames"] == 5 and data["geometry"] == 0 and not data["metric_pose"]
    with (output / "measurements.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 5 and all(r["mode"] == "LOST" and not r["center_x"] for r in rows)
    for name in ("hsv", "contrast", "comparison"):
        assert inspect_video(output / (name+".mp4"))["frames"] == 5
    with pytest.raises(FileExistsError):
        evaluate(record, output)
