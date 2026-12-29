"""Offline 13.1E tests including scripted editor interaction without a display."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from real_video.annotations import Annotations, new_label, validate
from real_video.annotate_video import Draft, edit, paint, pixel, preview
from real_video.dataset import register
from real_video.video_reader import Frame

VIDEO = dict(width=320, height=180, frames=5, last_timestamp_s=.4)
RECORD = dict(video=VIDEO, clip="one", sha256="a"*64)


def frame(index=0):
    return Frame(index, index/10, "decoder", np.zeros((180, 320, 3), np.uint8))


@pytest.mark.parametrize("change", [
    dict(frame=-1), dict(frame=5), dict(timestamp_s=float("nan")),
    dict(left=[[1, 2]]), dict(right=[[0, 1], [320, 2]]),
    dict(polygon=[[0, 0], [1, 1], [2, 2]]),
    dict(polygon=[[0, 0], [3, 4], [0, 3], [4, 0]]),
    dict(visibility="absent", threshold_visible=False, corners=[[1, 1]]),
    dict(threshold_visible=False, threshold=[[1, 1], [2, 2]]),
    dict(corners=[[n, 1] for n in range(5)]),
    dict(left=[[1, 1], [1, 1]]), dict(visibility="bad"),
])
def test_invalid_label(change):
    with pytest.raises(ValueError):
        validate(dict(new_label(frame()), **change), VIDEO)


def test_undo_and_coordinates():
    f = frame()
    draft = Draft(new_label(f))
    draft.change("threshold", [[1, 1], [10, 1]])
    assert draft.label["threshold_visible"]
    assert paint(f, draft.label, 320).any() and not f.image.any()
    draft.undo()
    assert draft.label == new_label(f)
    draft.change("visibility", "absent")
    validate(draft.label, VIDEO)
    assert pixel(479, 269, (480, 270), (1920, 1080)) == [1919, 1079]


def test_save_resume_and_source_binding(tmp_path):
    book = Annotations(RECORD, "runway", tmp_path)
    other = Annotations(RECORD, "runway", tmp_path)
    for i in (3, 0):
        f = frame(i)
        book.save(dict(new_label(f), visibility="partial"), f)
    assert list(Annotations(RECORD, "runway", tmp_path).labels) == [0, 3]
    with pytest.raises(ValueError, match="changed"):
        other.save(new_label(frame()), frame())
    with pytest.raises(ValueError, match="mismatch"):
        Annotations(dict(RECORD, sha256="b"*64), "runway", tmp_path)
    with pytest.raises(ValueError, match="mismatch"):
        Annotations(RECORD, "whole_track", tmp_path)
    with pytest.raises(ValueError, match="disagree"):
        book.save(new_label(frame()), frame(1))
    with pytest.raises(ValueError):
        book.save(dict(new_label(frame()), left=[[3, 4]]), frame())
    assert len(json.loads(book.path.read_text())["labels"]) == 2


def test_editor_and_preview(tmp_path, monkeypatch):
    path = tmp_path / "demo.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10., (320, 180))
    assert writer.isOpened()
    for _ in range(5):
        writer.write(frame().image)
    writer.release()
    rec = register(path, "demo", "flight", source="synthetic", registry=tmp_path/"meta")
    book = Annotations(rec, "runway", tmp_path/"labels")
    actions = iter(["v", (100, 200), (10, 400), "d", "s", "d", "v", "s", "[", "]", "q"])
    callbacks = []
    def wait(_):
        key = next(actions)
        if isinstance(key, tuple):
            callbacks[0](cv2.EVENT_LBUTTONDOWN, *key, 0, None)
            return -1
        return ord(key)
    for name in ("namedWindow", "imshow", "destroyAllWindows"):
        monkeypatch.setattr(cv2, name, lambda *args: None)
    monkeypatch.setattr(cv2, "setMouseCallback", lambda title, fn: callbacks.append(fn))
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *args: 1.)
    monkeypatch.setattr(cv2, "waitKey", wait)
    edit(path, book, 0)
    loaded = Annotations(rec, "runway", tmp_path/"labels")
    assert list(loaded.labels) == [0, 1]
    assert len(loaded.labels[0]["left"]) == 2 and not loaded.labels[1]["left"]
    preview(path, loaded, tmp_path/"out")
    assert len(list((tmp_path/"out").glob("*.jpg"))) == 2
