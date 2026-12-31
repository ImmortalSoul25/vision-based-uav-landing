import cv2
import numpy as np
import pytest

from perception.surface_detector import candidates
from real_video.geometry_recovery import Recovery, RecoveryConfig, native_pair, refine
from real_video.geometry_report import summary
from real_video.geometry_review import select, convert
from real_video.hybrid import found, lost


def scene():
    image = np.full((270, 480, 3), (30, 130, 60), np.uint8)
    cv2.fillPoly(image, [np.array([[130, 58], [160, 58], [410, 210], [180, 210]])], (95, 95, 95))
    cv2.line(image, (145, 60), (295, 210), (255,)*3, 4)
    return image


def test_offset_keeps_default_unchanged():
    mask = np.uint8(scene()[:, :, 0] > 40)
    signal = np.float32(1-mask)
    assert not candidates(mask, signal)
    assert candidates(mask, signal, offset=True)
    raw, gated, _, info = Recovery().process(scene(), 0., lost())
    assert found(raw) and found(gated) and info["votes"] > 1


def test_no_propagation_or_time_reversal():
    model = Recovery()
    image = scene()
    model.process(image, 0, lost())
    result = model.process(np.zeros_like(image), .05, lost())
    assert not any(found(r) for r in result[:3])
    with pytest.raises(ValueError):
        model.process(image, .05, lost())
    with pytest.raises(ValueError):
        model.process(image[:100], .1, lost())


def test_native_pair_and_flat_refinement():
    p = native_pair(dict(fit=np.array([[-1, 1], [110, 120]]), start=15, end=70),
                    (180, 320), (1280, 720))
    assert p["left_b"] == 443 and p["right_b"] == 480
    assert p["left_y_min"] == 61.5
    assert refine(p, np.zeros((180, 320)), (1280, 720)) == p


def test_draft_centres_and_source_guard():
    log = dict(frame=1, timestamp_s=.1, clock="decoder")
    entry = dict(clip="a", sha256="source", width=1280, height=720)
    r = dict(**log, clip="a", sha256="source", left=[[1, 1], [1, 3]],
             right=[[9, 1], [11, 3]], visibility="partial")
    label = convert(r, entry, log)
    assert label["center_320"] == [[5, 1], [5.5, 2], [6, 3]]
    assert label["left"][0] == [5.5, 5.5]
    for update in ({"frame": 2}, {"left": [[1, 1], [1, 1]]}, {"right": [[0, 1], [0, 3]]}):
        with pytest.raises(ValueError):
            convert(dict(r, **update), entry, log)


def test_sampling_and_rejection_denominator():
    assert select(11, {2, 6}) == [1, 5]
    with pytest.raises(ValueError):
        select(2, {1})
    row = dict(group="Q", model="test", visibility="partial", available=False, result="miss")
    result = summary([row, dict(row, visibility="absent", result="negative")], "Q", "test")
    assert result["positives"] == result["absent"] == 1 and result["center_samples"] == 0


@pytest.mark.parametrize("kwargs", [{"thresholds": (.1, .1)}, {"memory_s": 0}, {"max_top": np.nan}])
def test_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        RecoveryConfig(**kwargs)
