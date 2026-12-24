import numpy as np
import pytest

from dynamics.aircraft_state import (
    AircraftState,
    AircraftCommand,
    AircraftConfig
)

from dynamics.fixed_wing import (
    FixedWingAircraft,
    wrap_angle
)


def test_state_vector():

    state = AircraftState()

    assert state.to_vector().shape == (7,)


def test_state_roundtrip():

    state = AircraftState(
        distance_m=100,
        cross_track_m=5,
        altitude_m=20
    )

    recovered = AircraftState.from_vector(
        state.to_vector()
    )

    assert recovered == state


def test_straight_flight():

    aircraft = FixedWingAircraft()

    command = AircraftCommand()

    for _ in range(20):

        aircraft.step(command, dt=0.05)

    assert aircraft.state.distance_m == pytest.approx(45)

    assert aircraft.state.cross_track_m == pytest.approx(0)

    assert aircraft.state.altitude_m == pytest.approx(10)


def test_right_bank():

    aircraft = FixedWingAircraft()

    command = AircraftCommand(
        roll_deg=20
    )

    for _ in range(40):

        aircraft.step(command)

    assert aircraft.state.roll_deg > 0

    assert aircraft.state.yaw_deg > 0

    assert aircraft.state.cross_track_m > 0


def test_left_bank():

    aircraft = FixedWingAircraft()

    command = AircraftCommand(
        roll_deg=-20
    )

    for _ in range(40):

        aircraft.step(command)

    assert aircraft.state.roll_deg < 0

    assert aircraft.state.yaw_deg < 0

    assert aircraft.state.cross_track_m < 0


def test_descent():

    aircraft = FixedWingAircraft()

    command = AircraftCommand(
        gamma_deg=-5
    )

    for _ in range(40):

        aircraft.step(command)

    assert aircraft.state.altitude_m < 10

    assert aircraft.state.gamma_deg < 0


def test_climb():

    aircraft = FixedWingAircraft()

    command = AircraftCommand(
        gamma_deg=5
    )

    for _ in range(40):

        aircraft.step(command)

    assert aircraft.state.altitude_m > 10


def test_command_saturation():

    aircraft = FixedWingAircraft()

    command = AircraftCommand(
        airspeed_mps=100,
        roll_deg=90,
        gamma_deg=-50
    )

    limited = aircraft.limit_command(command)

    assert limited.airspeed_mps == 25

    assert limited.roll_deg == 30

    assert limited.gamma_deg == -12


def test_roll_response():

    aircraft = FixedWingAircraft()

    command = AircraftCommand(
        roll_deg=20
    )

    for _ in range(10):

        aircraft.step(command, dt=0.05)

    expected = 20 * (1 - np.exp(-1))

    assert aircraft.state.roll_deg == pytest.approx(
        expected,
        abs=0.001
    )


def test_steady_turn_rate():

    state = AircraftState(
        roll_rad=np.radians(20),
        airspeed_mps=15
    )

    aircraft = FixedWingAircraft(state=state)

    command = AircraftCommand(
        roll_deg=20
    )

    derivatives = aircraft.derivatives(
        state.to_vector(),
        command
    )

    expected = (
        9.81 * np.tan(np.radians(20)) / 15
    )

    assert derivatives[6] == pytest.approx(expected)


def test_pitch_gamma_relation():

    state = AircraftState(
        gamma_rad=np.radians(-5)
    )

    assert state.pitch_deg(3) == pytest.approx(-2)


def test_angle_wrapping():

    angle = wrap_angle(np.radians(190))

    assert np.degrees(angle) == pytest.approx(-170)


def test_invalid_time_step():

    aircraft = FixedWingAircraft()

    with pytest.raises(ValueError):

        aircraft.step(
            AircraftCommand(),
            dt=-0.05
        )


def test_invalid_integration_method():

    aircraft = FixedWingAircraft()

    with pytest.raises(ValueError):

        aircraft.step(
            AircraftCommand(),
            method="invalid"
        )


def test_invalid_time_constant():

    config = AircraftConfig(
        tau_roll=0
    )

    with pytest.raises(ValueError):

        FixedWingAircraft(config=config)


def test_rk4_more_accurate_than_euler():

    euler_aircraft = FixedWingAircraft()

    rk4_aircraft = FixedWingAircraft()

    command = AircraftCommand(
        roll_deg=20
    )

    for _ in range(5):

        euler_aircraft.step(
            command,
            dt=0.1,
            method="euler"
        )

        rk4_aircraft.step(
            command,
            dt=0.1,
            method="rk4"
        )

    expected = 20 * (1 - np.exp(-1))

    euler_error = abs(
        euler_aircraft.state.roll_deg - expected
    )

    rk4_error = abs(
        rk4_aircraft.state.roll_deg - expected
    )

    assert rk4_error < euler_error


def test_turn_symmetry():

    right = FixedWingAircraft()

    left = FixedWingAircraft()

    for _ in range(40):

        right.step(
            AircraftCommand(roll_deg=20)
        )

        left.step(
            AircraftCommand(roll_deg=-20)
        )

    assert right.state.cross_track_m == pytest.approx(
        -left.state.cross_track_m
    )

    assert right.state.distance_m == pytest.approx(
        left.state.distance_m
    )

    assert right.state.yaw_deg == pytest.approx(
        -left.state.yaw_deg
    )