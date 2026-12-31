import random

import numpy as np
from PIL import Image
import pytest

pytest.importorskip("torch")
from ml.reliability import Robust, occlude
from ml.thresholds import calibration, metrics, sweep


def test_aircraft_override_and_immutability():
    source = Image.new("RGB", (320, 180))
    truth = Image.new("L", source.size, 1)
    frame, mask = occlude(source, truth, random.Random(42))
    changed = np.asarray(frame).any(2)
    assert np.array_equal(changed, np.asarray(mask) == 0)
    assert changed.any() and not changed[:100].any()
    assert np.asarray(truth).min() == 1 and not np.asarray(source).any()


def test_negative_slot_and_repeatability():
    image = Image.new("RGB", (100, 100))
    pos = image, Image.new("L", image.size, 1)
    neg = image, Image.new("L", image.size, 0)
    ds = Robust([pos]*16, ([pos], [neg]))
    assert (ds[0][1] == 1).any() and not (ds[1][1] == 1).any()
    assert (ds[0][0] == ds[0][0]).all()


def test_calibration_ignore_and_endpoints():
    y = np.array([0, 1, 255])
    score = calibration(np.array([0., 1., .9]), y)
    assert score["brier"] == score["ece"] == 0
    assert sum(score["counts"]) == 2
    with pytest.raises(ValueError):
        calibration(np.array([np.nan, 1., .1]), y)


def test_threshold_budget():
    y = np.array([[[1, 1]], [[0, 255]]])
    p = np.array([[[.71, .98]], [[.65, 1.]]])
    result = sweep(p, y, ["marked", "fork"])
    assert result["selected"]["threshold"] == .7
    assert result["selected"]["f05"] == 1
    assert result["layouts"]["fork"][0]["false_frames"] == 1
    assert result["layouts"]["fork"][1]["false_frames"] == 0
    assert metrics(p, y, .98)["tp"] == 0
    with pytest.raises(ValueError):
        sweep(p, y*0, ["marked", "fork"])
