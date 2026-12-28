"""Wind signs, time integration, sensing isolation and terminal continuity."""

import math

import numpy as np
import pytest

from dynamics.aircraft_state import AircraftCommand, AircraftState
from dynamics.fixed_wing import FixedWingAircraft
from dynamics.wind import WindProfile
from simulation.closed_loop_approach import run_approach, scenario_state
from simulation.terminal_landing import run_terminal_landing


@pytest.mark.parametrize("kwargs", [
    {"duration_s": 0}, {"start_s": -1}, {"along_mps": math.nan}, {"gust_right_mps": math.inf},
])
def test_invalid_wind(kwargs):
    with pytest.raises(ValueError):
        WindProfile(**kwargs)


@pytest.mark.parametrize("method", ["rk4", "euler"])
def test_steady_wind_changes_only_translation(method):
    aircraft = FixedWingAircraft(wind=WindProfile(-3, 4))
    state = aircraft.step(AircraftCommand(), dt=0.05, method=method)
    np.testing.assert_allclose(state.to_vector(), [59.4, 0.2, 10, 15, 0, 0, 0])
    speed, track = aircraft.wind.ground_motion(state, 0.05)
    assert speed == pytest.approx(math.hypot(12, 4))
    assert track == pytest.approx(math.degrees(math.atan2(4, 12)))


def test_gust_rk4_substeps_and_integral():
    wind = WindProfile(gust_right_mps=4, duration_s=2)
    assert wind.at(0) == wind.at(2) == (0, 0)
    assert wind.at(1) == (0, 4)
    aircraft = FixedWingAircraft(wind=wind)
    for _ in range(10):
        aircraft.step(AircraftCommand())
    # Integral of 4 sin²(pi*t/2) from 0 to 0.5.
    assert aircraft.state.cross_track_m == pytest.approx(1 - 2 / math.pi, abs=1e-6)
    for _ in range(30):
        aircraft.step(AircraftCommand())
    assert aircraft.state.cross_track_m == pytest.approx(4)


def test_stationary_track_undefined():
    speed, track = WindProfile(-15).ground_motion(AircraftState(), 0)
    assert speed == 0 and math.isnan(track)


def test_filter_does_not_receive_simulator_wind():
    initial = scenario_state("centered")
    calm, windy = [
        run_approach(initial, "filtered_vision", wind=wind, max_time=0.1)
        for wind in (WindProfile(), WindProfile(right_mps=3))
    ]
    assert calm.samples[1].navigation == windy.samples[1].navigation
    assert windy.samples[1].truth.cross_track_m - calm.samples[1].truth.cross_track_m == pytest.approx(0.15)


def test_terminal_uses_absolute_gust_time_and_rollout_track():
    wind = WindProfile(gust_right_mps=1, start_s=11, duration_s=2)
    run = run_approach(scenario_state("centered"), "ground_truth", wind=wind)
    landing = run_terminal_landing(run)
    contact = landing.touchdown
    assert contact.cross_track_m > 0
    assert contact.track_deg > contact.yaw_deg
    assert landing.samples[-1].cross_track_m > contact.cross_track_m


def test_headwind_and_tailwind_change_arrival_time():
    times = [
        run_approach(scenario_state("centered"), "ground_truth", wind=WindProfile(speed)).samples[-1].time_s
        for speed in (-3, 0, 3)
    ]
    assert times[0] > times[1] > times[2]
