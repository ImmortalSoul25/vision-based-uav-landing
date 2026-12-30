"""Segmentation mask and editor regression tests. No local recordings required."""

from copy import deepcopy
import json

import cv2
import numpy as np
from PIL import Image
import pytest

from real_video.annotate_masks import Draft, Editor, View, edit
from real_video.dataset import digest
from real_video.segmentation import Label, blank, export, frames, rasterize, sources
from real_video.video_reader import Frame

SHA = "a"*64


def frame(i=0):
    return Frame(i, i/10, "decoder", np.zeros((60, 100, 3), np.uint8))


def box(k, x, y, right, bottom):
    return dict(class_id=k, points=[[x, y], [right, y], [right, bottom], [x, bottom]])


def test_priority_union_and_unknown():
    doc = blank(SHA, frame())
    assert np.all(rasterize(doc) == 255)
    doc.update(visibility="visible", polygons=[box(255, 30, 30, 35, 35), box(3, 20, 20, 40, 40),
                box(1, 10, 10, 60, 50), box(1, 45, 10, 70, 50), box(2, 0, 0, 50, 50)])
    mask = rasterize(doc)
    assert mask.dtype == np.uint8
    assert mask[0, 0] == 2 and mask[10, 10] == 1 and mask[12, 48] == 1
    assert mask[25, 25] == 3 and mask[32, 32] == 255 and mask[59, 99] == 255
    doc["polygons"].reverse()
    np.testing.assert_array_equal(mask, rasterize(doc))


@pytest.mark.parametrize("changes", [
    dict(fill=1), dict(status="reviewed"), dict(status="reviewed", visibility="absent"),
    dict(visibility="absent", polygons=[box(1, 1, 1, 5, 5)]),
    dict(visibility="visible", polygons=[box(1, 1, 1, 5, 5), box(3, 0, 0, 9, 9)]),
    dict(polygons=[box(4, 0, 0, 9, 9)]), dict(polygons=[box(1, 0, 0, 100, 59)]),
    dict(polygons=[box(1, 1, 1, 1, 5)]), dict(copied_from=0),
    dict(polygons=[dict(class_id=1, points=[[0, 0], [7, 7], [6, 0], [0, 9]])]),
])
def test_invalid(changes):
    with pytest.raises(ValueError):
        rasterize(dict(blank(SHA, frame()), **changes))


def test_stale_and_drift(tmp_path):
    a = Label(SHA, frame(), tmp_path)
    b = Label(SHA, frame(), tmp_path)
    a.save(dict(a.doc, visibility="absent", fill=0, status="reviewed"))
    with pytest.raises(ValueError, match="changed"):
        b.save(b.doc)
    with pytest.raises(ValueError, match="mismatch"):
        Label(SHA, Frame(0, .03, "decoder", frame().image), tmp_path)
    with pytest.raises(ValueError):
        a.save(dict(a.doc, sha256="b"*64))


def test_copy_undo_redo():
    previous = dict(blank(SHA, frame()), status="reviewed", visibility="visible", fill=0,
                    polygons=[box(1, 0, 0, 9, 9)])
    d = Draft(blank(SHA, frame(2)))
    d.copy_previous(previous)
    assert d.doc["status"] == "draft" and d.doc["fill"] == 255
    assert d.doc["visibility"] == "unknown" and d.doc["copied_from"] == 0
    d.undo()
    assert not d.doc["polygons"]
    d.undo(True)
    assert d.doc["polygons"] == previous["polygons"]
    with pytest.raises(ValueError):
        d.copy_previous(previous)
    with pytest.raises(ValueError):
        Draft(blank("b"*64, frame(2))).copy_previous(previous)


def test_zoom_vertex_and_history(tmp_path):
    f = frame()
    view = View(f.image)
    old = view.original(520, 275)
    view.zoom(520, 275, 2)
    assert old == view.original(520, 275)
    editor = Editor(f.image, Label(SHA, f, tmp_path))
    for pt in [(10, 10), (90, 10), (90, 50)]:
        editor.mouse(cv2.EVENT_LBUTTONDOWN, *editor.view.project(pt), 0, None)
    with pytest.raises(ValueError):
        editor.key("s")
    editor.key("\r")
    editor.key("b")
    saved = deepcopy(editor.label.doc)
    editor.mouse(cv2.EVENT_LBUTTONDOWN, *editor.view.project([10, 10]), 0, None)
    editor.mouse(cv2.EVENT_MOUSEMOVE, *editor.view.project([15, 12]), 0, None)
    editor.mouse(cv2.EVENT_LBUTTONUP, 0, 0, 0, None)
    assert editor.draft.doc["polygons"][0]["points"][0] == [15, 12]
    assert editor.draft.doc["status"] == "draft"
    with pytest.raises(ValueError):
        editor.key("q")
    editor.key("u")
    assert editor.draft.doc == saved
    editor.key("y")
    editor.key("r")
    assert editor.draft.doc == saved


def test_image_export(tmp_path):
    pics, labels = tmp_path/"pics", tmp_path/"labels"
    pics.mkdir()
    path = pics/"misnamed.png"
    Image.new("RGB", (100, 60), "red").save(path, format="JPEG")
    assert sources(pics) == [path]
    f = next(frames(path))
    assert f.image[0, 0, 2] > 250
    label = Label(digest(path), f, labels)
    doc = dict(label.doc, visibility="visible", polygons=[box(1, 0, 0, 50, 59),
               box(3, 10, 10, 20, 20), box(2, 60, 10, 70, 20)])
    label.save(doc)
    with pytest.raises(ValueError, match="No eligible"):
        export(path, tmp_path/"empty", root=labels)
    label.save(dict(doc, status="reviewed"))
    out = tmp_path/"out"
    export(pics, out, root=labels)
    binary = cv2.imread(str(next(out.glob("*_binary.png"))), -1)
    assert binary.shape == (60, 100) and binary.dtype == np.uint8
    assert list(binary[12, [0, 12, 62, 99]]) == [1, 0, 0, 255]
    with pytest.raises(FileExistsError):
        export(path, out, root=labels)
    Image.new("RGB", (100, 60), "blue").save(path)
    with pytest.raises(ValueError, match="No eligible"):
        export(path, tmp_path/"changed", root=labels)


def test_video_editor_and_export(tmp_path, monkeypatch):
    movie = tmp_path/"sample.avi"
    writer = cv2.VideoWriter(str(movie), cv2.VideoWriter_fourcc(*"MJPG"), 10, (100, 60))
    assert writer.isOpened()
    for _ in range(3):
        writer.write(frame().image)
    writer.release()
    labels = tmp_path/"labels"
    actions = iter([(230, 100), (800, 100), (800, 500), "\r", "b", "d", "c", "s", "a", "q"])
    callbacks = []

    def wait(_):
        action = next(actions)
        if isinstance(action, tuple):
            callbacks[-1](cv2.EVENT_LBUTTONDOWN, *action, 0, None)
            return -1
        return ord(action)

    for k in ("namedWindow", "imshow", "destroyWindow"):
        monkeypatch.setattr(cv2, k, lambda *args: None)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *args: 1.)
    monkeypatch.setattr(cv2, "setMouseCallback", lambda title, cb: callbacks.append(cb))
    monkeypatch.setattr(cv2, "waitKey", wait)
    edit(movie, root=labels)
    export(movie, tmp_path/"reviewed", root=labels)
    export(movie, tmp_path/"all", drafts=True, root=labels)
    assert len(list((tmp_path/"reviewed").glob("*_classes.png"))) == 1
    items = json.loads((tmp_path/"all/manifest.json").read_text())["items"]
    assert [item["status"] for item in items] == ["reviewed", "draft"]
    assert items[1]["copied_from"] == 0 and items[1]["frame"] == 1
