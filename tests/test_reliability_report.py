from pathlib import Path

import numpy as np
import pytest

from real_video.neural_report import draw, report
from real_video.reliability_report import common


def test_common_subset():
    def row(i, result="match", visibility="partial"):
        return dict(clip="a", frame=i, result=result, visibility=visibility)
    assert common([[row(0), row(1), row(2)], [row(0), row(1, "skip"), row(2, "negative", "absent")]]) == {("a", 0)}
    with pytest.raises(ValueError):
        common([[row(1)], [row(0)]])


def test_overlay_threshold():
    image = np.zeros((180, 320, 3), np.uint8)
    scores = np.full((180, 320), .7)
    lost = dict(mode="LOST")
    log = dict(frame=0, timestamp_s=0, baseline=lost, surface=lost)
    args = (image, scores, log, (320, 180), "fixture", None)
    assert draw(*args)[-1, -1, 1] > 0
    assert not draw(*args, threshold=.7)[-1, -1].any()


@pytest.mark.parametrize("threshold", [0, 1, float("nan")])
def test_invalid_threshold_before_loading(threshold):
    with pytest.raises(ValueError):
        report(Path(), Path(), Path(), Path(), threshold)
