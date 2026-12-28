"""Causality, reproducibility and dropout checks for the sensor experiment."""

from dataclasses import replace

import numpy as np
import pytest

from dynamics.aircraft_state import AircraftState
from dynamics.wind import WindProfile
from estimation.state_estimator import NavigationState
from simulation.closed_loop_approach import run_approach
from simulation.evaluate_sensors import NOISY
from simulation.recovery import simulate_mission
from simulation.sensors import Channel, SensorConfig, SensorSuite, SensorUnavailable, Stream


@pytest.mark.parametrize("kwargs", [
    {"stride": 0}, {"delay": -1}, {"max_age_s": np.nan},
    {"outage": (2, 1)}, {"drop_probability": 1.1},
])
def test_bad_channel(kwargs):
    with pytest.raises(ValueError):
        Channel(**kwargs)


def test_schedule_holds_until_delivery_and_expires_by_capture_age():
    stream = Stream(Channel(stride=2, delay=1, max_age_s=0.1, outage=(0.2, 1)), 1)
    samples = [stream.update(i * 0.05, lambda rng: i) for i in range(6)]
    assert samples == [(0, 0), (0, 0), (0, 0), (0.1, 2), (0.1, 2), None]


def test_repeatable_noise_and_bias():
    def series(config):
        suite = SensorSuite(config)
        for tick in range(8):
            suite.observe(AircraftState(), WindProfile(), tick * 0.05, None, 0.05, 9.81)
        return suite.log

    assert series(NOISY) == series(NOISY)
    assert series(NOISY) != series(replace(NOISY, seed=17))
    assert series(SensorConfig(air_bias_mps=1))[0]["airspeed_mps"] == 16


def test_delayed_frame_projected_once_with_measured_velocity():
    suite = SensorSuite(SensorConfig(camera=Channel(delay=2)))
    pose = NavigationState(60, 0, 10, 0)
    samples = [
        suite.observe(AircraftState(), WindProfile(-3, 2), tick * 0.05,
                      pose if tick == 2 else None, 0.05, 9.81)
        for tick in range(6)
    ]
    assert samples[2][2] is None and samples[3][2] is None
    assert samples[4][3] == pytest.approx(0.1)
    assert samples[4][2].as_array() == pytest.approx([58.8, 0.2, 10, 0])
    assert samples[5][2] is None


def test_missing_gps_cannot_be_refreshed_by_handoff():
    sensors = SensorSuite(SensorConfig(gps=Channel(drop_probability=1)))
    mission = simulate_mission(WindProfile(), sensors=sensors)
    assert mission.attempts[0].reason == "GPS missing or stale"
    assert mission.outcome == "GPS_UNAVAILABLE"
    assert not mission.recovery


def test_invalid_airspeed():
    suite = SensorSuite(SensorConfig(air_bias_mps=-20))
    with pytest.raises(SensorUnavailable):
        suite.observe(AircraftState(), WindProfile(), 0, None, 0.05, 9.81)


def test_capture_age_survives_delayed_correction():
    sensors = SensorSuite(SensorConfig(camera=Channel(delay=2)))
    run = run_approach(AircraftState(distance_m=150, altitude_m=15), "filtered_vision",
                       compensate_wind=True, sensors=sensors, max_time=0.25)
    assert run.samples[4].correction_accepted
    assert run.samples[4].observation_age_s == pytest.approx(0.1)
