"""Regression tests for camera coverage, simulated recovery and contact alignment."""

import math

import pytest

from dynamics.wind import WindProfile
from simulation.closed_loop_approach import Termination, run_approach, scenario_state
from simulation.compare_wind import TRIALS
from simulation.evaluate_visibility import camera_renderer
from simulation.recovery import RecoveryConfig, simulate_mission
from simulation.terminal_landing import LandingConfig, LandingOutcome, run_terminal_landing


def test_wider_view_has_calibrated_shorter_focal_length():
    assert camera_renderer(90).renderer.camera.K[0, 0] < camera_renderer(70).renderer.camera.K[0, 0]


@pytest.mark.parametrize("kwargs", [{"max_retries": -1}, {"height_m": math.nan}, {"max_age_s": 0}])
def test_invalid_recovery_config(kwargs):
    with pytest.raises(ValueError):
        RecoveryConfig(**kwargs)


def test_recovery_keeps_clock_and_position_and_retries_once():
    mission = simulate_mission(TRIALS["late_shift"], mode="ground_truth")
    first, second = mission.attempts
    assert first.termination is Termination.GO_AROUND
    last = first.samples[-1]
    assert last.command is None
    assert mission.recovery[0]["time_s"] == last.time_s
    assert mission.recovery[0]["along_m"] == -last.truth.distance_m
    assert {r["phase"] for r in mission.recovery} == {"CLIMB", "CIRCUIT", "INTERCEPT"}
    assert min(r["height_m"] for r in mission.recovery) > 0
    assert second.samples[0].time_s == pytest.approx(mission.recovery[-1]["time_s"] + 0.05)
    assert second.samples[0].truth.altitude_m == pytest.approx(15, abs=0.2)
    assert second.termination is Termination.THRESHOLD_REACHED


def test_missing_first_image_and_no_gps_prevents_recovery():
    mission = simulate_mission(WindProfile(), outage=(0, 1), gps_available=lambda t: False)
    assert mission.outcome == "GPS_UNAVAILABLE"
    assert not mission.recovery and mission.terminal is None


def test_gps_loss_mid_climb():
    mission = simulate_mission(TRIALS["late_shift"], mode="ground_truth", gps_available=lambda t: t < 11)
    assert mission.outcome == "GPS_UNAVAILABLE"
    assert mission.recovery[-1]["time_s"] < 11


def test_circuit_only():
    mission = simulate_mission(TRIALS["late_shift"], mode="ground_truth", config=RecoveryConfig(max_retries=0))
    assert mission.outcome == "GPS_CIRCUIT_COMPLETE"
    assert len(mission.attempts) == 1
    assert mission.terminal is None


def test_timeout_prevents_retry():
    mission = simulate_mission(TRIALS["late_shift"], mode="ground_truth", config=RecoveryConfig(timeout_s=1))
    assert mission.outcome == "CIRCUIT_TIMEOUT"
    assert len(mission.attempts) == 1


@pytest.mark.parametrize("wind", [-3, 3])
def test_alignment_changes_heading_but_preserves_contact_path(wind):
    run = run_approach(scenario_state("centered"), "ground_truth",
                       wind=WindProfile(right_mps=wind), compensate_wind=True)
    original = run_terminal_landing(run)
    aligned = run_terminal_landing(run, config=LandingConfig(align_in_flare=True))
    assert original.outcome is LandingOutcome.TOUCHDOWN_LIMIT_EXCEEDED
    assert aligned.outcome is LandingOutcome.STOPPED_ON_RUNWAY
    assert abs(aligned.touchdown.side_speed_mps) < 0.8
    assert aligned.touchdown.cross_track_m == original.touchdown.cross_track_m
    assert abs(aligned.touchdown.yaw_deg) < abs(original.touchdown.yaw_deg)
    strict = run_terminal_landing(run, config=LandingConfig(align_in_flare=True, max_side_speed_mps=0.001))
    assert "side speed" in strict.reason
