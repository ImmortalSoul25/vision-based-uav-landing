import cv2
import numpy as np
import pytest

from camera.intrinsics import create_intrinsic_matrix

from camera.rotations import (
    body_to_world_rotation,
    body_to_camera_rotation
)

from perception.pose_estimation import (
    runway_object_points,
    estimate_pose
)


def generate_correspondences(
    position,
    roll=0,
    pitch=-5,
    yaw=0
):
    """
    Generate perfect image correspondences
    for a known aircraft pose.
    """

    K = create_intrinsic_matrix()

    object_points = runway_object_points()

    R_wb = body_to_world_rotation(
        roll_deg=roll,
        pitch_deg=pitch,
        yaw_deg=yaw
    )

    R_cb = body_to_camera_rotation()

    R_cw = R_cb @ R_wb.T

    position = np.asarray(
        position,
        dtype=np.float64
    ).reshape(3, 1)

    tvec = -R_cw @ position

    rvec, _ = cv2.Rodrigues(R_cw)

    image_points, _ = cv2.projectPoints(
        object_points,
        rvec,
        tvec,
        K,
        None
    )

    return image_points.reshape(-1, 2), K


def test_object_points_shape():

    points = runway_object_points()

    assert points.shape == (4, 3)


def test_object_points_planar():

    points = runway_object_points()

    assert np.allclose(points[:, 2], 0)


def test_runway_width():

    points = runway_object_points()

    width = np.linalg.norm(
        points[0] - points[1]
    )

    assert np.isclose(width, 15.0)


def test_runway_length():

    points = runway_object_points()

    length = np.linalg.norm(
        points[0] - points[3]
    )

    assert np.isclose(length, 150.0)


@pytest.mark.parametrize(
    "position, roll, pitch, yaw",
    [
        ([-60, 0, -10], 0, -5, 0),
        ([-60, 5, -10], 0, -5, 0),
        ([-60, -5, -10], 0, -5, 0),
        ([-60, 0, -10], 0, -5, 10),
        ([-60, 0, -10], 12, -5, 0),
        ([-80, 4, -15], 8, -7, 6)
    ]
)
def test_pose_recovery(
    position, roll, pitch, yaw
):

    image_points, K = generate_correspondences(
        position,
        roll,
        pitch,
        yaw
    )

    result = estimate_pose(image_points, K)

    assert result is not None

    assert np.allclose(
        result["position"],
        position,
        atol=1e-3
    )

    assert np.isclose(
        result["roll_deg"],
        roll,
        atol=1e-3
    )

    assert np.isclose(
        result["pitch_deg"],
        pitch,
        atol=1e-3
    )

    assert np.isclose(
        result["yaw_deg"],
        yaw,
        atol=1e-3
    )


def test_reprojection_error():

    image_points, K = generate_correspondences(
        [-60, 0, -10]
    )

    result = estimate_pose(image_points, K)

    assert result is not None

    assert (
        result["reprojection_rmse_px"] < 1e-3
    )


def test_invalid_point_count():

    K = create_intrinsic_matrix()

    with pytest.raises(ValueError):

        estimate_pose(
            np.zeros((3, 2)),
            K
        )


def test_degenerate_points():

    K = create_intrinsic_matrix()

    result = estimate_pose(
        np.zeros((4, 2)),
        K
    )

    assert result is None


def test_invalid_runway_dimensions():

    with pytest.raises(ValueError):

        runway_object_points(
            runway_width=-15
        )


def test_invalid_image_points():

    K = create_intrinsic_matrix()

    points = np.full((4, 2), np.nan)

    with pytest.raises(ValueError):

        estimate_pose(points, K)