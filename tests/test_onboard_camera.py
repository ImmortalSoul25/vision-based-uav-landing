import math

import numpy as np
import pytest

from dynamics.fixed_wing import AircraftState

from camera.onboard_camera import (
    aircraft_to_camera_pose,
    OnboardCamera
)


def make_state(**kwargs):

    values = {
        "distance_m": 60.0,
        "cross_track_m": 0.0,
        "altitude_m": 10.0,
        "airspeed_mps": 15.0,
        "roll_rad": 0.0,
        "gamma_rad": 0.0,
        "yaw_rad": 0.0
    }

    values.update(kwargs)

    return AircraftState(**values)


def dummy_renderer(pose):

    return np.zeros(
        (720, 1280, 3),
        dtype=np.uint8
    )


def test_position_conversion():

    state = make_state(
        distance_m=60,
        cross_track_m=5,
        altitude_m=10
    )

    pose = aircraft_to_camera_pose(state)

    assert pose.distance_m == 60
    assert pose.cross_track_m == 5
    assert pose.altitude_m == 10


def test_roll_conversion():

    state = make_state(
        roll_rad=math.radians(12)
    )

    pose = aircraft_to_camera_pose(state)

    assert pose.roll_deg == pytest.approx(12)


def test_yaw_conversion():

    state = make_state(
        yaw_rad=math.radians(-10)
    )

    pose = aircraft_to_camera_pose(state)

    assert pose.yaw_deg == pytest.approx(-10)


def test_level_flight_pitch():

    state = make_state()

    pose = aircraft_to_camera_pose(state)

    assert pose.pitch_deg == pytest.approx(3)


def test_descent_pitch():

    state = make_state(
        gamma_rad=math.radians(-5)
    )

    pose = aircraft_to_camera_pose(state)

    assert pose.pitch_deg == pytest.approx(-2)


def test_climb_pitch():

    state = make_state(
        gamma_rad=math.radians(5)
    )

    pose = aircraft_to_camera_pose(state)

    assert pose.pitch_deg == pytest.approx(8)


def test_custom_angle_of_attack():

    state = make_state(
        gamma_rad=math.radians(-5)
    )

    pose = aircraft_to_camera_pose(
        state,
        alpha_deg=4
    )

    assert pose.pitch_deg == pytest.approx(-1)


def test_invalid_altitude():

    state = make_state(altitude_m=-1)

    with pytest.raises(ValueError):
        aircraft_to_camera_pose(state)


def test_nonfinite_state():

    state = make_state(
        cross_track_m=float("nan")
    )

    with pytest.raises(ValueError):
        aircraft_to_camera_pose(state)


def test_camera_output():

    camera = OnboardCamera(dummy_renderer)

    image = camera.capture(make_state())

    assert image.shape == (720, 1280, 3)
    assert image.dtype == np.uint8


def test_invalid_renderer():

    with pytest.raises(TypeError):
        OnboardCamera(None)


def test_invalid_image():

    camera = OnboardCamera(
        lambda pose: None
    )

    with pytest.raises(TypeError):
        camera.capture(make_state())


def test_invalid_image_shape():

    camera = OnboardCamera(
        lambda pose: np.zeros(
            (720, 1280),
            dtype=np.uint8
        )
    )

    with pytest.raises(ValueError):
        camera.capture(make_state())


def test_renderer_receives_updated_pose():

    received_poses = []

    def renderer(pose):

        received_poses.append(pose)

        return dummy_renderer(pose)

    camera = OnboardCamera(renderer)

    camera.capture(
        make_state(distance_m=60)
    )

    camera.capture(
        make_state(distance_m=40)
    )

    assert received_poses[0].distance_m == 60
    assert received_poses[1].distance_m == 40