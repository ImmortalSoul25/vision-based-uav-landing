import numpy as np
from PIL import Image
import pytest

from real_video.neural_inputs import resize
from real_video.neural_report import longest_empty, pixels, prediction, proxy, temporal, digest


def test_resize_padding():
    frame, box = resize(Image.new("RGB", (640, 640), "red"))
    assert box == (70, 0, 180, 180)
    assert tuple(frame[0, 69]) == (124, 116, 104)
    assert tuple(frame[0, 70]) == (255, 0, 0)


def test_proxy_centres_and_clipping():
    mask = np.zeros((10, 20), bool)
    mask[1:6, 3:12] = True
    row = proxy(mask, 80, 40)
    assert row["left_b"] == pytest.approx(13.5)
    assert row["right_b"] == pytest.approx(45.5)
    assert row["left_y_min"] == 5.5
    mask[3, 6] = False
    assert proxy(mask, 80, 40)["mode"] == "LOST"
    mask[:, :12] = True
    assert proxy(mask, 80, 40)["mode"] == "LOST"


def test_ignore_and_aircraft():
    mask = np.array([True, True, True, False])
    result = pixels(mask, np.array([1, 3, 255, 1]))
    assert result["iou"] == 1/3
    assert result["fp"] == result["aircraft_fp"] == 1
    assert pixels(mask, np.array([1, 255, 255, 1]))["iou"] is None


def test_blanks():
    a = np.zeros((3, 3), bool)
    assert temporal(a, a)["temporal_iou"] is None
    assert temporal(~a, a)["toggle"] == 1
    assert longest_empty([dict(area=x) for x in [0, 1, 0, 0]]) == 2


def test_invalid_map(tmp_path):
    path = tmp_path/"p.npy"
    np.save(path, np.array([np.nan], np.float32))
    with pytest.raises(ValueError, match="Invalid"):
        prediction(path, digest(path), (1,))
    with pytest.raises(ValueError, match="Changed"):
        prediction(path, "wrong", (1,))


def test_video_replay_report(tmp_path, monkeypatch):
    import json
    from real_video import neural_report as report
    monkeypatch.setattr(report, "ROOT", tmp_path)
    folder = tmp_path/"sample"
    folder.mkdir()
    source = tmp_path/"source"
    source.write_bytes(b"fixture")
    logs = folder/"frames.jsonl"
    lost = dict(mode="LOST")
    logs.write_text("\n".join(json.dumps(dict(frame=i, timestamp_s=i/25, clock="decoder",
                                            baseline=lost, surface=lost, resize_ms=0,
                                            baseline_ms=0, surface_ms=0)) for i in range(2)))
    np.save(folder/"rgb.npy", np.zeros((2, 180, 320, 3), np.uint8))
    probs = np.zeros((2, 180, 320), np.float32)
    probs[1, :, 80:240] = 1
    np.save(tmp_path/"sample.npy", probs)
    entry = dict(clip="sample", path="source", frames=2, width=320, height=180, fps=25,
                 sha256=digest(source), last_timestamp=.04, log_hash=digest(logs),
                 rgb_hash=digest(folder/"rgb.npy"), box=[0, 0, 320, 180])
    manifest = tmp_path/"clips.json"
    manifest.write_text(json.dumps([entry]))
    (tmp_path/"inference.json").write_text(json.dumps(dict(
        checkpoint="fixture", timing={}, stills=[], inputs=digest(manifest),
        predictions={"sample": digest(tmp_path/"sample.npy")})))
    drafts = tmp_path/"drafts.json"
    drafts.write_text("{}")
    report.report(tmp_path, tmp_path, tmp_path/"out", drafts)
    result = json.loads((tmp_path/"out/summary.json").read_bytes())
    assert result["frames"] == 2
    assert result["nonempty"] == result["proxy"] == result["toggle"] == 1
