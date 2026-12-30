"""Exercise the road review workflow without opening a desktop window."""
import json

import cv2
import numpy as np
import pytest

from real_video.prepare_dataset import prepare
from real_video.road_review import build, open_editor, propose, warning_rows
from real_video.verify_dataset import verify


def road():
    mask = np.zeros((100, 120), np.uint8)
    cv2.fillPoly(mask, [np.int32([[50, 10], [70, 10], [110, 99], [10, 99]])], 1)
    return mask.astype(bool)


@pytest.mark.parametrize("branch", ["none", "junction", "gap", "bend"])
def test_segment(branch):
    mask = road()
    if branch == "junction":
        mask[50:60, 60:] = True
    if branch == "gap":
        mask[50:60, 60] = False
    if branch == "bend":
        mask[:60] = np.roll(mask[:60], 20, axis=1)
    points, reason = propose(mask)
    assert points and reason in ("partial", "fit")
    filled = cv2.fillPoly(np.zeros(mask.shape, np.uint8), [np.int32(points)], 1)
    assert not (filled & ~mask).any()
    if branch != "none":
        assert points[0][1] >= 60
    else:
        assert filled.sum() > .8*mask.sum()


def test_abstain():
    with pytest.raises(ValueError):
        propose(np.zeros((10, 10)))
    for mask in (np.zeros_like(road()), np.ones_like(road()), road()[::-1]):
        assert propose(mask) == ([], "manual")


def test_warning_rows():
    outlines = [[[10, 0], [40, 0], [40, 99], [10, 99]],
                [[60, 40], [80, 40], [80, 60], [60, 60]]]
    flags = warning_rows(outlines, (100, 100))
    assert flags[50] and not flags[10]
    assert not warning_rows(outlines[:1], (100, 100)).any()


def queue(tmp_path):
    root = tmp_path/"data"
    folder = root/"incoming/roads_01/train"
    folder.mkdir(parents=True)
    cv2.imwrite(str(folder/"a.jpg"), road().astype(np.uint8))
    doc = dict(images=[dict(id=1, file_name="a.jpg", width=120, height=100)],
               categories=[dict(id=1, name="road")],
               annotations=[dict(id=1, category_id=1, image_id=1,
                                 segmentation=[[50, 10, 70, 10, 110, 99, 10, 99]])])
    (folder/"_annotations.coco.json").write_text(json.dumps(doc))
    out = tmp_path/"review"
    prepare(root, tmp_path/"snap")
    build(root, tmp_path/"snap", out)
    row = json.loads((out/"queue.jsonl").read_text())
    return root, out, row


def test_review_and_reimport(tmp_path):
    root, out, row = queue(tmp_path)
    _, editor = open_editor(root, out, row)
    assert editor.render("test").size and not editor.label.path.exists()
    editor.key("p")
    with pytest.raises(ValueError):
        editor.key("n")
    editor.draft.doc["polygons"][0]["points"][0][0] += 1
    editor.key("s")
    prepare(root, tmp_path/"draft")
    assert verify(tmp_path/"draft")["classes"] == 0
    editor.key("b")
    _, reopened = open_editor(root, out, row)
    assert reopened.label.doc["status"] == "reviewed"
    assert reopened.label.doc["polygons"][0]["points"] != row["points"]
    for key in ("n", "p"):
        with pytest.raises(ValueError):
            reopened.key(key)
    prepare(root, tmp_path/"checked")
    assert verify(tmp_path/"checked")["classes"] == 1


def test_reject_skip_and_stale_source(tmp_path):
    root, out, row = queue(tmp_path)
    path, editor = open_editor(root, out, row)
    assert editor.key("d") == "d" and not editor.rejection.exists()
    assert editor.key("n") == "d" and editor.rejection.exists()
    assert not editor.label.path.exists()
    path.write_bytes(b"changed")
    with pytest.raises(ValueError):
        open_editor(root, out, row)


def test_insert_extra_vertices(tmp_path):
    root, out, row = queue(tmp_path)
    _, editor = open_editor(root, out, row)
    editor.key("p")
    for i in (0, 2):
        points = editor.draft.doc["polygons"][0]["points"]
        x, y = editor.view.project([np.mean(points[i:i+2], axis=0)])[0]
        editor.mouse(cv2.EVENT_LBUTTONDOWN, int(x), int(y), cv2.EVENT_FLAG_CTRLKEY, None)
        editor.mouse(cv2.EVENT_LBUTTONUP, int(x), int(y), 0, None)
    editor.key("b")
    _, saved = open_editor(root, out, row)
    assert len(saved.label.doc["polygons"][0]["points"]) == 6
