import numpy as np
import pytest

from perception.adaptive_geometry import (
    adaptive_reference_y,
    estimate_adaptive_geometry
)

from perception.hybrid_perception import (
    PerceptionMode,
    PerceptionConfig,
    HybridPerception,
    validate_pose,
    validate_boundary,
    select_measurement
)


@pytest.fixture
def valid_pose():

    return {
        "distance_to_threshold_m": 60.0,
        "cross_track_error_m": 5.0,
        "altitude_m": 10.0,
        "roll_deg": 0.0,
        "pitch_deg": -5.0,
        "yaw_deg": 0.0,
        "reprojection_rmse_px": 0.5
    }


def test_adaptive_reference():

    left = [[100, 320], [80, 430]]

    right = [[200, 340], [220, 420]]

    y = adaptive_reference_y(
        left,
        right,
        fraction=0.85
    )

    assert y == pytest.approx(408.0)


def test_no_common_span():

    left = [[100, 100], [80, 200]]

    right = [[200, 300], [220, 400]]

    assert adaptive_reference_y(
        left, right
    ) is None


def test_invalid_fraction():

    with pytest.raises(ValueError):

        adaptive_reference_y(
            [[100, 100], [80, 200]],
            [[200, 100], [220, 200]],
            fraction=1.5
        )


def test_centered_geometry():

    left = {
        "a": -0.5,
        "b": 320.0
    }

    right = {
        "a": 0.5,
        "b": 320.0
    }

    left_points = [
        [220, 200],
        [120, 400]
    ]

    right_points = [
        [420, 200],
        [520, 400]
    ]

    geometry = estimate_adaptive_geometry(
        left,
        right,
        left_points,
        right_points,
        (480, 641, 3)
    )

    assert geometry is not None

    assert geometry["lateral_error_px"] == pytest.approx(0)

    assert geometry["angular_error_deg"] == pytest.approx(0)

    assert geometry["reference_y"] == pytest.approx(370)


def test_valid_pose(valid_pose):

    assert validate_pose(
        valid_pose,
        PerceptionConfig()
    )


def test_invalid_altitude(valid_pose):

    valid_pose["altitude_m"] = -10

    assert not validate_pose(
        valid_pose,
        PerceptionConfig()
    )


def test_high_reprojection_error(valid_pose):

    valid_pose["reprojection_rmse_px"] = 5

    assert not validate_pose(
        valid_pose,
        PerceptionConfig()
    )


def test_nonfinite_pose(valid_pose):

    valid_pose["yaw_deg"] = np.nan

    assert not validate_pose(
        valid_pose,
        PerceptionConfig()
    )


def test_valid_boundary():

    boundary = {
        "rmse": 1.5,
        "inlier_ratio": 0.9
    }

    assert validate_boundary(
        boundary,
        PerceptionConfig()
    )


def test_bad_boundary():

    boundary = {
        "rmse": 5.0,
        "inlier_ratio": 0.9
    }

    assert not validate_boundary(
        boundary,
        PerceptionConfig()
    )


def test_full_pose_selection(valid_pose):

    result = select_measurement(
        pose=valid_pose,
        geometry={"lateral_error_px": 10}
    )

    assert result.mode == PerceptionMode.FULL_POSE

    assert result.has_pose
    assert result.has_geometry


def test_geometry_only_selection():

    result = select_measurement(
        geometry={"lateral_error_px": 10}
    )

    assert result.mode == PerceptionMode.GEOMETRY_ONLY

    assert result.pose is None

    assert result.has_geometry


def test_lost_selection():

    result = select_measurement()

    assert result.mode == PerceptionMode.LOST

    assert result.pose is None
    assert result.geometry is None


def test_empty_image():

    perception = HybridPerception()

    with pytest.raises(ValueError):

        perception.process(None)


def test_blank_image():

    image = np.zeros(
        (720, 1280, 3),
        dtype=np.uint8
    )

    image[:] = (67, 125, 80)

    perception = HybridPerception()

    result, _ = perception.process(image)

    assert result.mode == PerceptionMode.LOST