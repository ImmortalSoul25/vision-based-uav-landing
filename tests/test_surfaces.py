"""Module 12.4 synthetic appearance and image-only pose regression tests."""

import numpy as np
import pytest

from perception.runway_segmentation import segment_by_surroundings
from simulation.evaluate_surfaces import detectors
from simulation.surface_scene import CONTROLS, SURFACES, Scene, SurfaceRenderer, paint_texture


@pytest.mark.parametrize("args", [("snow",), ("track", "fog"), ("tar", "day", -1)])
def test_invalid_scene(args):
    with pytest.raises(ValueError):
        Scene(*args)


@pytest.mark.parametrize("image", [None, np.zeros((0, 3, 3), np.uint8),
                                   np.zeros((4, 4), np.uint8), np.zeros((4, 4, 3))])
def test_invalid_image(image):
    with pytest.raises(ValueError):
        segment_by_surroundings(image)


def test_repeatable_texture():
    original = np.zeros((120, 160, 3), np.uint8)
    corners = dict(top_left=(55, 20), bottom_right=(105, 100))
    def texture(seed):
        return paint_texture(original, corners, Scene("grass", seed=seed))
    assert np.array_equal(texture(1), texture(1))
    assert not np.array_equal(texture(1), texture(2))
    assert not original.any()


def test_relative_colour_and_missing_reference():
    image = np.full((60, 80, 3), (30, 90, 50), np.uint8)
    image[:, 30:50] = (40, 40, 120)
    mask, _ = segment_by_surroundings(image)
    assert np.all(mask[:, 30:50]) and np.count_nonzero(mask) == 1200
    assert np.array_equal(mask, segment_by_surroundings(image // 2)[0])
    image[:, :10] = 0
    assert not segment_by_surroundings(image)[0].any()


@pytest.mark.parametrize("surface", SURFACES + CONTROLS)
def test_rendered_approach(surface):
    renderer = SurfaceRenderer(Scene(surface))
    image, labels, _ = renderer.render([-45, 0, -6], roll_deg=0, pitch_deg=-2, yaw_deg=0)
    result, _ = detectors(renderer)["contrast"].process(image)
    assert ("centreline" in labels) == (surface in ("asphalt", "concrete"))
    if surface in CONTROLS:
        assert not {"corners", "runway_center", "physical_runway"}.intersection(labels)
        assert not result.has_pose
    else:
        assert result.has_pose
        assert abs(result.pose["distance_to_threshold_m"] - 45) < 2
        assert abs(result.pose["cross_track_error_m"]) < 0.5


@pytest.mark.parametrize("lighting", ["dim", "shadow", "haze"])
def test_close_range_does_not_invent_corners(lighting):
    renderer = SurfaceRenderer(Scene("track", lighting))
    image, _, _ = renderer.render([-7, 0, -2.61], roll_deg=0, pitch_deg=-2, yaw_deg=0)
    assert not detectors(renderer)["contrast"].process(image)[0].has_pose
