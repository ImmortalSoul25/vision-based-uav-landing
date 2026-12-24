import math

import numpy as np
import pytest

from guidance.controller import (
    GuidanceMeasurement,
    GuidanceConfig,
    ApproachController,
    wrap_angle_deg
)


def measurement(
    distance=100.0,
    cross_track=0.0,
    altitude=None,
    yaw=0.0
):
    if altitude is None:
        altitude = (
            2.0
            + distance * math.tan(math.radians(5))
        )

    return GuidanceMeasurement(
        distance_m=distance,
        cross_track_m=cross_track,
        altitude_m=altitude,
        yaw_deg=yaw
    )


def test_centered_aircraft():
    controller = ApproachController()

    command, _ = controller.compute_command(
        measurement()
    )

    assert command.roll_deg == pytest.approx(0)


def test_right_offset():
    controller = ApproachController()

    command, _ = controller.compute_command(
        measurement(cross_track=10)
    )

    assert command.roll_deg < 0


def test_left_offset():
    controller = ApproachController()

    command, _ = controller.compute_command(
        measurement(cross_track=-10)
    )

    assert command.roll_deg > 0


def test_positive_heading_error():
    controller = ApproachController()

    command, _ = controller.compute_command(
        measurement(yaw=10)
    )

    assert command.roll_deg < 0


def test_lateral_symmetry():
    controller = ApproachController()

    right, _ = controller.compute_command(
        measurement(cross_track=10)
    )

    left, _ = controller.compute_command(
        measurement(cross_track=-10)
    )

    assert right.roll_deg == pytest.approx(
        -left.roll_deg
    )


def test_bank_saturation():
    controller = ApproachController()

    command, _ = controller.compute_command(
        measurement(cross_track=1000)
    )

    assert command.roll_deg == pytest.approx(-25)


def test_desired_heading():
    controller = ApproachController()

    _, debug = controller.compute_command(
        measurement(cross_track=10)
    )

    expected = math.degrees(
        math.atan2(-10, 40)
    )

    assert debug["desired_heading_deg"] == (
        pytest.approx(expected)
    )


def test_on_glide_path():
    controller = ApproachController()

    command, _ = controller.compute_command(
        measurement()
    )

    assert command.gamma_deg == pytest.approx(-5)


def test_above_glide_path():
    controller = ApproachController()

    m = measurement()
    m.altitude_m += 3

    command, _ = controller.compute_command(m)

    assert command.gamma_deg < -5


def test_below_glide_path():
    controller = ApproachController()

    m = measurement()
    m.altitude_m -= 3

    command, _ = controller.compute_command(m)

    assert command.gamma_deg > -5


def test_descent_saturation():
    controller = ApproachController()

    command, _ = controller.compute_command(
        measurement(altitude=100)
    )

    assert command.gamma_deg == pytest.approx(-10)


def test_climb_saturation():
    controller = ApproachController()

    command, _ = controller.compute_command(
        measurement(distance=200, altitude=1)
    )

    assert command.gamma_deg == pytest.approx(5)


def test_threshold_height():
    controller = ApproachController()

    _, debug = controller.compute_command(
        measurement(distance=0)
    )

    assert debug["desired_altitude_m"] == (
        pytest.approx(2)
    )


def test_heading_feedforward():
    controller = ApproachController()

    command, _ = controller.compute_command(
        measurement(yaw=60)
    )

    expected = math.degrees(
        -math.atan(
            math.cos(math.radians(60))
            * math.tan(math.radians(5))
        )
    )

    assert command.gamma_deg == pytest.approx(
        expected
    )


def test_speed_command():
    controller = ApproachController()

    command, _ = controller.compute_command(
        measurement()
    )

    assert command.airspeed_mps == pytest.approx(15)


def test_angle_wrapping():
    assert wrap_angle_deg(190) == pytest.approx(-170)
    assert wrap_angle_deg(-358) == pytest.approx(2)


def test_invalid_measurement():
    controller = ApproachController()

    with pytest.raises(ValueError):
        controller.compute_command(
            measurement(cross_track=np.nan)
        )


def test_negative_distance():
    controller = ApproachController()

    with pytest.raises(ValueError):
        controller.compute_command(
            measurement(distance=-10)
        )


def test_invalid_lookahead():
    with pytest.raises(ValueError):
        ApproachController(
            GuidanceConfig(lookahead_m=0)
        )


def test_invalid_gain():
    with pytest.raises(ValueError):
        ApproachController(
            GuidanceConfig(heading_gain=-1)
        )