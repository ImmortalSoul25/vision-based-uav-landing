"""Numerical and transition checks for the simulation-only landing model."""

import math

import pytest

from dynamics.aircraft_state import AircraftState
from simulation.closed_loop_approach import (
    ApproachRun, ApproachSample, NavigationMode, Termination, run_approach, scenario_state,
)
from simulation.runway_world import RunwayWorld
from simulation.terminal_landing import (
    LandingConfig, LandingOutcome, LandingPhase, run_terminal_landing,
)


def handoff(**changes):
    state = AircraftState(distance_m=0.0, altitude_m=2.0, gamma_rad=math.radians(-5))
    for key, value in changes.items():
        setattr(state, key, value)
    return ApproachRun([ApproachSample(10, state, None)], Termination.THRESHOLD_REACHED, "")


@pytest.mark.parametrize("name", ["centered", "combined"])
def test_existing_approach_continues_from_interpolated_threshold(name):
    approach = run_approach(scenario_state(name), NavigationMode.GROUND_TRUTH)
    landing = run_terminal_landing(approach)
    assert landing.outcome is LandingOutcome.STOPPED_ON_RUNWAY
    first = landing.samples[0]
    before, after = approach.samples[-2:]
    assert before.time_s < first.time_s < after.time_s
    assert first.along_runway_m == 0
    phases = list(dict.fromkeys(sample.phase for sample in landing.samples))
    assert phases == list(LandingPhase)
    contact = landing.touchdown
    assert contact.altitude_m == 0
    assert 0 < -contact.vertical_speed_mps < LandingConfig().max_touchdown_sink_mps
    assert contact.vertical_speed_mps == pytest.approx(
        contact.airspeed_mps * math.sin(math.radians(contact.gamma_deg))
    )
    assert landing.samples[-1].ground_speed_mps == pytest.approx(0)
    assert all(a.time_s < b.time_s for a, b in zip(landing.samples, landing.samples[1:]))


def test_rollout_matches_constant_deceleration_distance_and_time():
    config = LandingConfig(rollout_deceleration_mps2=3)
    landing = run_terminal_landing(handoff(yaw_rad=math.radians(2)), config=config)
    contact, end = landing.touchdown, landing.samples[-1]
    distance = math.hypot(
        end.along_runway_m - contact.along_runway_m,
        end.cross_track_m - contact.cross_track_m,
    )
    assert distance == pytest.approx(contact.ground_speed_mps ** 2 / 6)
    assert end.time_s - contact.time_s == pytest.approx(contact.ground_speed_mps / 3)
    assert end.airspeed_mps is None and end.altitude_m == 0


@pytest.mark.parametrize(("runway", "yaw_deg", "edge_field", "edge"), [
    (RunwayWorld(length=40), 0, "along_runway_m", 40),
    (RunwayWorld(width=6), 3, "cross_track_m", 3),
])
def test_rollout_stops_at_first_runway_boundary(runway, yaw_deg, edge_field, edge):
    landing = run_terminal_landing(handoff(yaw_rad=math.radians(yaw_deg)), runway=runway)
    assert landing.outcome is LandingOutcome.RUNWAY_EXIT
    final = landing.samples[-1]
    assert getattr(final, edge_field) == pytest.approx(edge)
    assert final.ground_speed_mps > 0


@pytest.mark.parametrize(("settings", "expected"), [
    ({"runway": RunwayWorld(length=5)}, LandingOutcome.TOUCHDOWN_OUTSIDE_RUNWAY),
    ({"config": LandingConfig(max_touchdown_sink_mps=0.2)}, LandingOutcome.TOUCHDOWN_LIMIT_EXCEEDED),
    ({"config": LandingConfig(flare_height_m=0.1)}, LandingOutcome.TOUCHDOWN_LIMIT_EXCEEDED),
    ({"config": LandingConfig(max_airborne_time_s=0.03)}, LandingOutcome.AIRBORNE_TIMEOUT),
])
def test_distinct_flight_failures(settings, expected):
    landing = run_terminal_landing(handoff(), **settings)
    assert landing.outcome is expected
    assert all(sample.phase is not LandingPhase.ROLLOUT for sample in landing.samples)
    if expected is LandingOutcome.AIRBORNE_TIMEOUT:
        assert landing.touchdown is None
        assert landing.samples[-1].time_s == pytest.approx(10.03)


def test_rejected_approach_cannot_initialize_terminal_phase():
    approach = ApproachRun([], Termination.NAVIGATION_UNAVAILABLE, "Lost pose")
    landing = run_terminal_landing(approach)
    assert landing.outcome is LandingOutcome.NO_THRESHOLD_HANDOFF
    assert landing.reason == "Lost pose"
    assert landing.samples == []


def test_outside_runway_at_threshold_is_invalid():
    landing = run_terminal_landing(handoff(cross_track_m=8))
    assert landing.outcome is LandingOutcome.INVALID_HANDOFF


def test_handoff_below_flare_height_starts_in_flare():
    landing = run_terminal_landing(handoff(altitude_m=0.5))
    assert landing.samples[0].phase is LandingPhase.FLARE


@pytest.mark.parametrize("settings", [
    {"dt": math.nan},
    {"config": LandingConfig(rollout_deceleration_mps2=0)},
    {"config": LandingConfig(flare_gamma_deg=-8)},
    {"config": LandingConfig(flare_speed_mps=16)},
])
def test_invalid_terminal_settings(settings):
    with pytest.raises(ValueError):
        run_terminal_landing(handoff(), **settings)
