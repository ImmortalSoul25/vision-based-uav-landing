"""Synthetic regression cases for M.9 and M.10. No release or weights required."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from PIL import Image

from ml.evaluate import breakdown, evaluate, geometry, measure, select, summary
from ml.segmentation import LandingDataset


def row(positive=True):
    return dict(id=1, family="f", frame=1, dataset="campus", weather="clear",
                material="asphalt", scale="small", flags=[], touches_border=False,
                pixels={"1": int(positive)}, split="train")


def test_cache_before_augmentation(monkeypatch):
    pair = Image.new("RGB", (64, 64), "white"), Image.new("L", (64, 64), 1)
    monkeypatch.setattr("ml.segmentation.load_pair", lambda *a: pair)
    data = LandingDataset(None, [row()], (64, 64), augment=True)
    x, y, _ = data[0]
    data.preload()
    monkeypatch.setattr("ml.segmentation.load_pair", lambda *a: pytest.fail("reread"))
    torch.testing.assert_close(x, data[0][0])
    torch.testing.assert_close(y, data[0][1])
    data.epoch = 10
    assert not torch.equal(x, data[0][0])


def test_geometry_missing_and_split_rows():
    y = np.zeros((5, 12), np.uint8)
    y[:, 2:6] = 1
    y[2, 3] = 255
    y[3, 1] = 255
    y[4, :2] = 1
    pred = np.zeros_like(y, bool)
    pred[0, 4:8] = True
    pred[1, [2, 5]] = True
    assert geometry(pred, y) == dict(target_rows=2, shared_rows=1, edge_error_sum=2.,
                                     center_error_sum=2.)
    score = summary([measure(row(), pred, y)])
    assert score["coverage"] == .5 and score["center_mae_px"] == 2.


def test_ignore_negative_and_micro():
    target = np.uint8([[0, 1, 1, 255]])
    a = measure(row(), np.array([[False, True, False, True]]), target)
    b = measure(row(False), np.array([[True, False, False, True]]), np.uint8([[0, 0, 0, 255]]))
    c = measure(row(False), np.array([[False, False, False, True]]), np.uint8([[0, 0, 0, 255]]))
    result = summary([a, b, c])
    assert result["iou"] == pytest.approx(1/3)
    assert result["mean_positive_iou"] == .5
    assert result["negative_frame_rate"] == .5
    assert result["negative_ge_1pct"] == 1 and result["negative_max_pct"] == 25.
    assert result["coverage"] is None
    assert summary([c])["iou"] is None
    assert len(list(breakdown([a, b, c]))) == 8
    with pytest.raises(ValueError):
        measure(row(), np.zeros_like(target, bool), np.zeros_like(target))


def test_selection_and_reject_diagnostics(tmp_path):
    assert select([dict(epoch=i, eval_iou=v) for i, v in enumerate([None, .2, .7, .7, .4])]) == 2
    with pytest.raises(ValueError):
        select([])
    (tmp_path/"config.json").write_text('{"mode": "overfit"}')
    with pytest.raises(ValueError, match="full"):
        evaluate(tmp_path, tmp_path/"out")
