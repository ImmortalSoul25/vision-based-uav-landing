"""13.2J tests use independent synthetic images, labels and clips."""

import json

import cv2
import numpy as np
from PIL import Image
import pytest

from real_video.dataset import digest
from real_video.dataset_review import group_rows
from real_video.import_masks import (coco_entries, convert_coco, convert_png, geometry,
                                     polygon_mask, read_key, scale_bin)
from real_video.prepare_dataset import prepare, repair_paths, select_video
from real_video.segmentation import Label, frames
from real_video.verify_dataset import verify


def ann(name, poly):
    return name, dict(segmentation=[poly], iscrowd=0)


BOX = [0, 0, 6, 0, 6, 4, 0, 4]


def test_pixel_center_and_union():
    mask = polygon_mask((6, 8), [BOX, [4, 0, 8, 0, 8, 4, 4, 4]])
    assert mask.sum() == 32
    assert mask[3, 7] and not mask[4, 7]


@pytest.mark.parametrize("parts", [[], [[1, 2, 3]], [[1, 1, 2, 2, 3, 3]],
                                   [[-1, 0, 1, 0, 2, 3]], {"counts": "abc"}])
def test_reject_bad_mask(parts):
    with pytest.raises(ValueError):
        polygon_mask((8, 8), parts)


def test_whole_track():
    row = dict(flags=[])
    line = ann("dividingLine", [3, 0, 4, 0, 4, 6, 3, 6])
    m = convert_coco((6, 8), [ann("ground", BOX), line], "track", row)
    assert m[1, 3] == 1 and m[5, 3] == 255 and row["instances"] == 1
    assert convert_coco((6, 8), [line], "track", row) is None
    assert "missing_ground" in row["flags"]


def test_road():
    row = dict(flags=[])
    m = convert_coco((6, 8), [ann("Road", BOX), ann("Road2", BOX)], "road", row)
    assert set(np.unique(m)) == {2, 255}
    assert set(row["flags"]) == {"road_alias", "multiple_instances"}
    with pytest.raises(ValueError):
        convert_coco((6, 8), [ann("vehicle", BOX)], "road", row)


def test_subpixel_fragment_keeps_main_road():
    row = dict(flags=[])
    tiny = ann("road", [0, 0, .1, 0, 0, .1])
    m = convert_coco((6, 8), [ann("road", BOX), tiny], "road", row)
    assert row["flags"] == ["subpixel_instance"]
    assert row["instances"] == 1 and (m == 2).sum() == 24
    assert convert_coco((6, 8), [tiny], "road", row) is None


def test_palette(tmp_path):
    path = tmp_path/"mask.png"
    im = Image.new("P", (3, 2))
    im.putpalette([128, 0, 0, 0, 0, 0])
    im.putpixel((1, 0), 1)
    im.save(path)
    row = dict(flags=[])
    mask, raw = convert_png(path, (2, 3), None, row)
    assert mask is None and raw[0, 0, 2] == 128
    assert row["rgb_pixels"] == {"800000": 5, "000000": 1}
    key = tmp_path/"key.json"
    key.write_text(json.dumps(dict(rgb={"800000": 1, "000000": 255}, source="test",
                                   permission="fixture")))
    m, _ = convert_png(path, (2, 3), read_key(key), row)
    assert m[0, 1] == 255 and m[0, 0] == 1
    with pytest.raises(ValueError):
        convert_png(path, (2, 3), {"rgb": {}}, row)
    with pytest.raises(ValueError):
        convert_png(path, (3, 2), None, row)
    key.write_text('{"rgb":{"800000":1}}')
    with pytest.raises(ValueError):
        read_key(key)


def test_bins_and_geometry():
    assert [scale_bin(v) for v in (0, .001, 1, 5, 20)] == ["none", "tiny", "small", "medium", "large"]
    m = np.full((32, 80), 255, np.uint8)
    for i in range(32):
        m[i, 32-i:48+i] = 1
    assert geometry(m, 1)["edge_shape"] == "straight_candidate"
    assert geometry(m, 2)["edge_shape"] == "insufficient"


def test_duplicate_closure_and_similarity():
    rows = [dict(id=i, family=f, split=s, sha256=h, flags=[], mask_sha256=i)
            for i, (f, s, h) in enumerate([("a", "train", "1"), ("a", "train", "2"),
                                          ("b", "test", "2"), ("c", "valid", "3")])]
    for i in (0, 3):
        rows[i].update(_gray=np.ones((3, 4), np.uint8), dhash=str(i))
    assert len(group_rows(rows)) == 1
    assert rows[2]["duplicate_of"] == 1 and "label_conflict" in rows[1]["flags"]
    assert all(r["group_size"] == 4 and "split_overlap" in r["flags"] for r in rows)


def dataset(tmp_path):
    root = tmp_path/"data"
    folder = root/"incoming/airport_runways_01/train"
    folder.mkdir(parents=True)
    Image.new("RGB", (8, 6)).save(folder/"a.jpg")
    doc = dict(images=[dict(id=i, file_name=name, width=8, height=6)
                       for i, name in enumerate(("a.jpg", "missing.jpg"))],
               categories=[dict(id=1, name="runway")],
               annotations=[dict(id=1, category_id=1, image_id=0, segmentation=[BOX])])
    path = folder/"_annotations.coco.json"
    path.write_text(json.dumps(doc))
    return root, path, doc


def test_bad_coco_links(tmp_path):
    _, path, doc = dataset(tmp_path)
    doc["images"][0]["file_name"] = "../escape.jpg"
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        list(coco_entries(path))
    doc["annotations"][0]["image_id"] = 12
    with pytest.raises(ValueError, match="reference"):
        path.write_text(json.dumps(doc))
        list(coco_entries(path))


def test_airport_markings_and_occlusion():
    rows = [("Aircraft", {"bbox": [1, 1, 2, 2]}), ("L", {}), ("3", {}),
            ann("Runway", BOX)]
    m = convert_coco((6, 8), rows, "marked_airport", {"flags": []})
    assert m[1, 1] == 255 and m[0, 0] == 1 and m[5, 7] == 255
    assert convert_coco((6, 8), [("Runway", {"bbox": [0, 0, 6, 4]})],
                        "marked_airport", {"flags": []}) is None


@pytest.mark.parametrize("status", [None, "draft", "reviewed"])
def test_road_requires_segment_review(tmp_path, status):
    root, path, doc = dataset(tmp_path)
    doc["categories"][0]["name"] = "Road"
    path.write_text(json.dumps(doc))
    folder = root/"incoming/roads_01"
    path.parent.parent.rename(folder)
    source = folder/"train/a.jpg"
    if status:
        label = Label(digest(source), next(frames(source)), root/"annotations/segmentation_v1")
        label.save(dict(label.doc, status=status, visibility="visible", polygons=[
            dict(class_id=1, points=[[0, 0], [3, 0], [3, 5], [0, 5]]),
            dict(class_id=2, points=[[5, 0], [7, 0], [7, 5], [5, 5]])]))
    out = tmp_path/"out"
    prepare(root, out)
    assert verify(out)["binary"] == int(status == "reviewed")
    row = json.loads((out/"samples.jsonl").read_text().splitlines()[0])
    if status == "reviewed":
        binary = cv2.imread(str(out/row["binary"]), -1)
        assert list(binary[2, [1, 4, 6]]) == [1, 255, 0]
    else:
        assert row["role"] == "road_pending"


def test_end_to_end(tmp_path):
    root, _, _ = dataset(tmp_path)
    out = tmp_path/"out"
    prepare(root, out)
    reg = json.loads((out/"registry.json").read_text())
    assert reg["rows"] == 2
    rows = [json.loads(line) for line in (out/"samples.jsonl").read_text().splitlines()]
    assert rows[1]["status"] == "missing" and rows[0]["training_ready"] is False
    assert rows[0]["pixels"]["1"] == 24
    assert cv2.imread(str(out/rows[0]["binary"]), -1)[5, 7] == 255
    assert "__ROWS__" not in (out/"index.html").read_text(encoding="utf8")
    with pytest.raises(FileExistsError):
        prepare(root, out)
    assert verify(out)["binary"] == 1
    assert cv2.imwrite(str(out/rows[0]["binary"]), np.zeros((6, 8), np.uint8))
    with pytest.raises(ValueError, match="binary conversion"):
        verify(out)


def test_png_hold_and_invalid_mask(tmp_path):
    root = tmp_path/"data"
    folder = root/"incoming/airport_runways_02"
    for sub in ("Images", "Labels"):
        (folder/sub).mkdir(parents=True)
        Image.new("RGB", (8, 6), (128, 0, 0)).save(folder/sub/"one.png")
    Image.new("RGB", (9, 6)).save(folder/"Images/two.png")
    out = tmp_path/"out"
    prepare(root, out)
    rows = [json.loads(line) for line in (out/"samples.jsonl").read_text().splitlines()]
    assert rows[0]["status"] == "quarantined" and rows[0]["red_pct"] == 100
    assert rows[1]["status"] == "invalid"
    assert verify(out)["classes"] == 0


def test_shortlist_does_not_propagate_to_copies(tmp_path):
    root, path, doc = dataset(tmp_path)
    copy = path.parent/"missing.jpg"
    copy.write_bytes((path.parent/"a.jpg").read_bytes())
    shortlist = tmp_path/"picks.csv"
    shortlist.write_text("dataset,split,path,sha256,review\n"
                         f"airport_runways_01,train,a.jpg,{digest(copy)},pick\n")
    prepare(root, tmp_path/"out", shortlist=shortlist)
    stream = (tmp_path/"out/samples.jsonl").read_text().splitlines()
    original, duplicate = map(json.loads, stream)
    assert original["selection"] == "pick" and duplicate["selection"] == ""
    assert "label_conflict" in duplicate["flags"]


def test_video_selection_and_repair(tmp_path):
    for d in ("videos", "metadata", "preview", "binary", "classes", "frames"):
        (tmp_path/d).mkdir()
    p = tmp_path/"videos/new.avi"
    writer = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"MJPG"), 10, (80, 64))
    assert writer.isOpened()
    for _ in range(12):
        writer.write(np.zeros((64, 80, 3), np.uint8))
    writer.release()
    sha = digest(p)
    rec = dict(source="recorded", clip="old", path=str(tmp_path/"old.avi"), sha256=sha)
    meta = tmp_path/"metadata/old.json"
    meta.write_text(json.dumps(rec))
    repair_paths(tmp_path)
    assert json.loads(meta.read_text()) == dict(rec, path=str(p.resolve()))
    f = next(f for f in frames(p) if f.index == 3)
    label = Label(sha, f, tmp_path/"annotations/segmentation_v1")
    label.save(dict(label.doc, fill=0, visibility="absent"))
    rows = []
    info = select_video(p, tmp_path, tmp_path, rows, 1., {})
    assert info["frames"] == 12 and [r["frame"] for r in rows] == [0, 3, 11]
    assert rows[1]["status"] == "draft" and rows[1]["pixels"]["0"] == 5120
    assert all((tmp_path/r["extracted"]).is_file() for r in rows)
    group_rows(rows)
    assert not any("duplicate_of" in r for r in rows)
