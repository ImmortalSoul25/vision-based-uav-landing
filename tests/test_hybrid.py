import hashlib
import json

import numpy as np
import pytest

from real_video.hybrid import Hybrid, Settings, boundaries, discrepancy, exclude, fill, found, lost
from real_video.hybrid_replay import archives, summarize, METHODS


def field():
    p = np.zeros((180, 320), np.float32)
    p[60:, 80:240] = .9
    return p


def test_local_rejection_does_not_erase_edges():
    a = field()
    b = a.copy()
    b[130:, 145:180] = 0
    b[121:125, 145:180] = 0
    b[140:, 80:95] = 0
    mask = exclude(a, b, Settings())
    assert not mask[140, 160] and mask[122, 160] and mask[160, 85]
    pair = boundaries(mask, (1280, 720), Settings())
    assert found(pair)
    assert pair["left_b"] == pytest.approx(321.5, abs=.01)
    assert pair["right_b"] == pytest.approx(957.5, abs=.01)


def test_clipped_short_and_nonfinite():
    p = field()
    p[:, :100] = 1
    assert not found(boundaries(p > .6, (320, 180), Settings()))
    p = field()
    p[:170] = 0
    assert not found(boundaries(p > .6, (320, 180), Settings()))
    p[0, 0] = np.nan
    with pytest.raises(ValueError):
        exclude(p, p, Settings())
    with pytest.raises(ValueError):
        Settings(threshold=1)


def test_temporal_confirmation_reset_and_gap():
    p = field()
    tracker = Hybrid((320, 180))
    a, b, c, _, d = tracker.process(0, lost(), p, p)
    assert found(a) and found(b) and not found(c) and d["reason"] == "fallback"
    assert found(tracker.process(.04, b, p, p)[2])
    assert not found(tracker.process(.08, b, None, p)[2])
    assert not found(tracker.process(.12, b, p, p)[2])
    assert not found(tracker.process(.5, b, p, p)[2])
    with pytest.raises(ValueError):
        tracker.process(.5, b, p, p)


def test_geometry_conflict_and_no_overlap():
    p = field()
    size = (320, 180)
    a = boundaries(p > .6, size, Settings())
    b = dict(a, left_b=140., right_b=299.)
    assert discrepancy(a, b) == pytest.approx(60/159)
    assert fill(a, p > .6, size) == 1
    assert Hybrid(size).process(0, b, p, p)[-1]["reason"] == "disagreement"
    assert discrepancy(a, dict(b, left_y_min=0, left_y_max=25)) is None
    assert not found(Hybrid(size).process(0, a, p, p*0)[1])


def test_archived_candidates_and_corruption(tmp_path):
    for mode in ("control", "balanced"):
        rows = []
        for epoch, (iou, recall, alarms) in enumerate([(.5, .6, 21), (.49, .7, 18), (.2, .9, 0)], 1):
            path = tmp_path/f"{mode}_{epoch}.pt"
            path.write_bytes(bytes([epoch]))
            rows.append(dict(epoch=epoch, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                             validation=dict(iou=iou, recall=recall, false_frames=alarms)))
        (tmp_path/f"{mode}.json").write_text(json.dumps(rows))
    result = archives(tmp_path)["control"]
    assert result["overlap"]["epoch"] == 1
    assert result["rejection"]["epoch"] == result["recall"]["epoch"] == 2
    path.write_bytes(b"changed")
    with pytest.raises(ValueError):
        archives(tmp_path)


def test_rejection_stays_in_denominator():
    scores = [dict(clip="test", model=m, frame=i, available=i == 0,
                   result="match" if i == 0 else "miss", coverage=.25)
              for m in METHODS for i in range(2)]
    result = summarize(scores, {("test", "0"), ("test", "1")})[0]
    assert result["references"] == 2 and result["matches"] == 1
    assert result["rejected"] == 1 and result["strong"] == 0


def test_numpy_coverage_json_export():
    scores = [dict(clip="test", model=m, frame=1, available=True,
                   result="match", coverage=np.float64(.8)) for m in METHODS]
    assert json.loads(json.dumps(summarize(scores, {("test", "1")})))[0]["strong"] == 1


def test_boundary_scaling_with_slope():
    cfg = Settings()
    mask = np.zeros((180, 320), bool)
    for y in range(60, 160):
        mask[y, 180-y:140+y] = True
    pair = boundaries(mask, (1280, 720), cfg)
    assert pair["left_a"] == pytest.approx(-1., abs=1e-5)
    assert pair["right_a"] == pytest.approx(1., abs=1e-5)
    assert pair["left_b"] == pytest.approx(723., abs=.01)
    assert pair["right_b"] == pytest.approx(556., abs=.01)
