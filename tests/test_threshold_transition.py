"""Threshold transition tests with independent visual and physical distances."""

import math

import numpy as np
import pytest

from camera.onboard_camera import OnboardCamera
from dynamics.aircraft_state import AircraftState
from perception.hybrid_perception import PerceptionMode, PerceptionResult
from simulation.closed_loop_approach import Termination, run_approach
from simulation.recovery import RecoveryConfig
from simulation.terminal_landing import run_terminal_landing
from simulation.threshold_transition import crossing_offset


@pytest.mark.parametrize("args", [
    (1.5, -0.1, 15, 0.05),  # a jump larger than measured travel
    (0.7, -0.05, -15, 0.05),
    (0.7, -0.05, 15, 0.05, 0.8),
    (0.7, -0.05, 15, 0.05, math.nan),
    (0.7, -0.05, 15, 0.1),
    (-0.1, -0.85, 15, 0.05),
])
def test_invalid_crossings(args):
    assert crossing_offset(*args) is None


def test_timing_and_uncertainty_boundary():
    assert crossing_offset(0.7, -0.05, 15, 0.05, 0.75) == pytest.approx(-0.05 / 15)
    assert crossing_offset(0.75, 0, 15, 0.05) == 0


def approach(monkeypatch, physical, guard=True, max_age=0.9):
    monkeypatch.setattr(OnboardCamera, "capture", lambda *args: np.zeros((1, 1, 3), np.uint8))
    result = PerceptionResult(PerceptionMode.FULL_POSE, pose={
        "distance_to_threshold_m": 0.7, "cross_track_error_m": 0,
        "altitude_m": 2.1, "yaw_deg": 0, "roll_deg": 0, "pitch_deg": 0,
        "reprojection_rmse_px": 0.1,
    })
    return run_approach(
        AircraftState(distance_m=physical, altitude_m=2.1), "filtered_vision",
        compensate_wind=True, transition_guard=guard, start_s=20,
        monitor=RecoveryConfig(max_age_s=max_age).monitor,
        process_image=lambda image: (result, {}), max_time=0.3,
    )


def test_early_crossing_preserves_command_and_physical_handoff(monkeypatch):
    run = approach(monkeypatch, 0.8)
    assert run.termination is Termination.THRESHOLD_REACHED
    first, held, last = run.samples
    assert held.navigation.distance < 0 < held.truth.distance_m
    assert held.command == first.command
    assert held.estimated_crossing_s == pytest.approx(20 + 0.7 / 15)
    assert last.command is None
    handoff = run_terminal_landing(run).samples[0]
    assert held.time_s < handoff.time_s < last.time_s
    assert handoff.along_runway_m == 0


def test_large_underestimate_cannot_extend_hold(monkeypatch):
    run = approach(monkeypatch, 10)
    assert run.termination is Termination.INVALID_NAVIGATION
    assert run.samples[1].estimated_crossing_s is not None
    assert run.samples[2].command is None


def test_stale_pose_preempts_hold(monkeypatch):
    run = approach(monkeypatch, 0.8, max_age=0.04)
    assert run.termination is Termination.GO_AROUND
    assert run.samples[-1].command is None
    assert run.samples[-1].estimated_crossing_s is None


def test_legacy_behavior_and_normal_crossing(monkeypatch):
    assert approach(monkeypatch, 0.8, guard=False).termination is Termination.INVALID_NAVIGATION
    normal = approach(monkeypatch, 0.6)
    assert normal.termination is Termination.THRESHOLD_REACHED
    assert all(s.estimated_crossing_s is None for s in normal.samples)
