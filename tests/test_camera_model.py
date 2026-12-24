import numpy as np
import pytest

from camera.intrinsics import (
    create_intrinsic_matrix,
    calculate_fov
)

from camera.rotations import (
    body_to_world_rotation,
    body_to_camera_rotation
)

from camera.camera_model import PinholeCamera

from simulation.runway_world import RunwayWorld

from simulation.camera_renderer import (
    RunwayCameraRenderer
)


def test_intrinsic_matrix():

    K = create_intrinsic_matrix()

    assert K.shape == (3, 3)

    assert K[0, 0] == pytest.approx(
        914.0147, abs=0.01
    )

    assert K[0, 2] == pytest.approx(639.5)

    assert K[1, 2] == pytest.approx(359.5)


def test_fov_recovery():

    K = create_intrinsic_matrix(
        horizontal_fov_deg=70
    )

    horizontal, vertical = calculate_fov(
        K, 1280, 720
    )

    assert horizontal == pytest.approx(70)

    assert 42 < vertical < 44


def test_rotation_identity():

    R = body_to_world_rotation()

    assert np.allclose(
        R, np.eye(3)
    )


def test_rotation_orthogonality():

    R = body_to_world_rotation(
        15, -10, 25
    )

    assert np.allclose(
        R.T @ R,
        np.eye(3)
    )

    assert np.linalg.det(R) == pytest.approx(1)


def test_body_camera_axes():

    R = body_to_camera_rotation()

    forward = np.array([1, 0, 0])

    assert np.allclose(
        R @ forward,
        [0, 0, 1]
    )


def test_world_to_camera():

    camera = PinholeCamera()

    points = camera.world_to_camera(
        [[0, 0, 0]],
        [-100, 3, -12]
    )

    assert np.allclose(
        points[0],
        [-3, 12, 100]
    )


def test_optical_axis_projection():

    camera = PinholeCamera()

    pixels, valid = (
        camera.project_camera_points(
            [[0, 0, 10]]
        )
    )

    assert valid[0]

    assert np.allclose(
        pixels[0],
        [639.5, 359.5]
    )


def test_numerical_projection():

    camera = PinholeCamera()

    pixels, valid = (
        camera.project_world_points(
            [[0, 0, 0]],
            [-100, 3, -12]
        )
    )

    assert valid[0]

    assert np.allclose(
        pixels[0],
        [612.0796, 469.1818],
        atol=0.01
    )


def test_behind_camera():

    camera = PinholeCamera()

    pixels, valid = (
        camera.project_camera_points(
            [[0, 0, -10]]
        )
    )

    assert not valid[0]

    assert np.isnan(pixels[0]).all()


def test_projection_matrix():

    camera = PinholeCamera()

    position = [-60, 3, -10]

    P = camera.projection_matrix(
        position, 5, -4, 8
    )

    world = np.array([30, 2, 0, 1])

    homogeneous = P @ world

    expected = (
        homogeneous[:2] / homogeneous[2]
    )

    pixels, valid = (
        camera.project_world_points(
            [world[:3]],
            position,
            5, -4, 8
        )
    )

    assert valid[0]

    assert np.allclose(
        pixels[0], expected
    )


def test_runway_dimensions():

    runway = RunwayWorld(
        length=150,
        width=15
    )

    corners = runway.corners()

    assert np.linalg.norm(
        corners[0] - corners[1]
    ) == pytest.approx(15)

    assert np.linalg.norm(
        corners[0] - corners[3]
    ) == pytest.approx(150)


def test_physical_homography():

    renderer = RunwayCameraRenderer()

    position = [-60, 3, -10]

    image, gt, H = renderer.render(
        position,
        roll_deg=5,
        pitch_deg=-4,
        yaw_deg=8
    )

    expected, valid = (
        renderer.camera.project_world_points(
            renderer.runway.corners(),
            position,
            5, -4, 8
        )
    )

    actual = np.array([
        gt["corners"]["top_left"],
        gt["corners"]["top_right"],
        gt["corners"]["bottom_right"],
        gt["corners"]["bottom_left"]
    ])

    assert np.all(valid)

    assert np.allclose(
        actual, expected, atol=1e-3
    )


def test_renderer_output():

    renderer = RunwayCameraRenderer()

    image, gt, H = renderer.render(
        [-60, 0, -10],
        pitch_deg=-5
    )

    assert image.shape == (720, 1280, 3)

    assert image.dtype == np.uint8

    assert H.shape == (3, 3)


def test_vanishing_point_translation_invariance():

    camera = PinholeCamera()

    R1, _ = camera.extrinsics(
        [-60, 0, -10], 0, -5, 8
    )

    R2, _ = camera.extrinsics(
        [-100, 5, -20], 0, -5, 8
    )

    v1 = camera.K @ R1[:, 0]
    v2 = camera.K @ R2[:, 0]

    v1 = v1[:2] / v1[2]
    v2 = v2[:2] / v2[2]

    assert np.allclose(v1, v2)


def test_invalid_camera_altitude():

    renderer = RunwayCameraRenderer()

    with pytest.raises(ValueError):

        renderer.render([-60, 0, 2])
