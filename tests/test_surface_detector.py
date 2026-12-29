"""Phase A tests use only generated scenes and temporary files."""

import cv2
import numpy as np
import pytest

from perception.surface_detector import SurfaceConfig, SurfaceDetector
from real_video.compare_surfaces import audit, check_source


def scene(offset=0, paint=True, red=False):
    image = np.full((270, 480, 3), (30, 130, 60), np.uint8)
    pts = np.array([[215, 60], [265, 60], [395, 250], [85, 250]])+[offset, 0]
    cv2.fillPoly(image, [pts.astype(np.int32)], (40, 50, 150) if red else (85, 85, 85))
    if paint:
        for x in range(-2, 3):
            cv2.line(image, (240+offset+6*x, 60), (240+offset+42*x, 250), (255,)*3, 3)
    return image


@pytest.mark.parametrize("red", [False, True])
@pytest.mark.parametrize("exposure", [.5, 1.])
def test_full_width_despite_lanes(red, exposure):
    image = (scene(red=red)*exposure).astype(np.uint8)
    info, lines = SurfaceDetector().process(cv2.resize(image, (960, 540)), 0)
    assert info["mode"] == "GEOMETRY_ONLY"
    for side, x in (("left", 170), ("right", 790)):
        line = lines[side]
        assert line["a"]*500+line["b"] == pytest.approx(x, abs=7)


@pytest.mark.parametrize("color", [(30, 130, 60), (120, 120, 120), (0, 0, 0)])
def test_unmarked_uniform_scene(color):
    assert not SurfaceDetector().process(np.full((270, 480, 3), color, np.uint8), 0)[1]


def test_bottom_only():
    image = np.full((270, 480, 3), (30, 130, 60), np.uint8)
    cv2.ellipse(image, (240, 280), (155, 60), 0, 0, 360, (200,)*3, -1)
    assert not SurfaceDetector().process(image, 0)[1]


def test_track_expiry_and_no_prediction():
    d = SurfaceDetector()
    assert d.process(scene(), 0)[1]
    assert d.process(scene(5), .03)[1]
    assert d.process(scene(65), .06)[0]["geometry_status"] == "jump"
    assert not d.process(np.zeros_like(scene()), .1)[1]
    assert d.process(scene(65), .31)[1]
    with pytest.raises(ValueError):
        d.process(scene(), .31)


def test_ambiguity():
    image = np.full((270, 480, 3), (30, 130, 60), np.uint8)
    for x in (120, 360):
        cv2.fillPoly(image, [np.array([[x-20, 50], [x+20, 50], [x+100, 240], [x-100, 240]])],
                     (90,)*3)
    assert SurfaceDetector().process(image, 0)[0]["geometry_status"] == "ambiguous"


def test_invalid():
    with pytest.raises(ValueError):
        SurfaceConfig(min_score=1.1)
    with pytest.raises(ValueError):
        SurfaceDetector().process(None, 0)
    with pytest.raises(ValueError):
        SurfaceDetector().process(scene(), float("nan"))


def test_audit():
    label = dict(left=[[215, 60], [85, 250]], right=[[265, 60], [395, 250]])
    assert audit(scene(), label)["audit"] == "measurable"
    assert audit(np.zeros_like(scene()), label)["audit"] == "weak_contrast"
    assert audit(scene(), dict(label, right=[[240, 0], [250, 30]]))["audit"] == "no_shared_rows"
    assert audit(scene(), dict(label, right=[]))["audit"] == "missing"


def test_snapshot_mismatch(tmp_path):
    from types import SimpleNamespace
    book = SimpleNamespace(path=tmp_path/"missing", labels={})
    record = dict(source="recorded", split="development", sha256="abc", video={})
    meta = dict(source_sha256="abc", video={}, labels=[], labels_sha256=None)
    check_source(meta, record, book)
    with pytest.raises(ValueError):
        check_source(dict(meta, labels=[{}]), record, book)
    with pytest.raises(ValueError):
        check_source(meta, dict(record, split="holdout"), book)



def test_road_lookalike_is_known_false_positive():
    """A gray road and an unmarked strip can have identical appearance."""
    road = scene(paint=False)
    assert SurfaceDetector().process(road, 0)[0]["mode"] == "GEOMETRY_ONLY"


def test_paired_report(tmp_path, monkeypatch):
    import csv
    import json
    from types import SimpleNamespace
    import real_video.compare_surfaces as runner
    from real_video.dataset import digest
    from real_video.video_reader import Frame

    base = tmp_path/"base"
    clip = base/"example"
    clip.mkdir(parents=True)
    (base/"clips.json").write_text('["example"]')
    frames = clip/"frames.csv"
    frames.write_text("frame,clock,timestamp_s,mode\n0,decoder,0,LOST\n")
    video = dict(width=480, height=270, frames=1, fps=30)
    label = dict(frame=0, timestamp_s=0, clock="decoder", visibility="partial",
                 provenance="manual", left=[[215, 60], [85, 250]], right=[[265, 60], [395, 250]],
                 polygon=[], corners=[], threshold=[])
    meta = dict(clip="example", source_sha256="abc", labels=[label], labels_sha256=None,
                split="development", target="whole_track", video=video, frames_sha256=digest(frames))
    (clip/"manifest.json").write_text(json.dumps(meta))
    record = dict(source="recorded", split="development", sha256="abc", video=video, path="test")
    book = SimpleNamespace(labels={0: label}, path=tmp_path/"missing")
    from contextlib import nullcontext
    monkeypatch.setattr(runner, "load", lambda name: record)
    monkeypatch.setattr(runner, "Annotations", lambda *args: book)
    monkeypatch.setattr(runner, "VideoReader", lambda path: nullcontext([Frame(0, 0, "decoder", scene())]))
    output = tmp_path/"paired"
    runner.compare(base, output)
    with (output/"scores.csv").open() as stream:
        assert [r["result"] for r in csv.DictReader(stream)] == ["miss", "match"]
    with pytest.raises(FileExistsError):
        runner.compare(base, output)
