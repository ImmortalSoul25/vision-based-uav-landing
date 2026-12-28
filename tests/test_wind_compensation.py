"""Regression checks for measured-velocity guidance and wind changes."""

import math

import pytest

from dynamics.wind import WindProfile
from estimation.state_estimator import MotionMeasurement, NavigationState, StateEstimator
from guidance.wind_guidance import VelocityMeasurement
from simulation.closed_loop_approach import Termination, run_approach, scenario_state
from simulation.terminal_landing import LandingOutcome, run_terminal_landing


def test_eastbound_runway_and_wind_subtraction():
    velocity = VelocityMeasurement.from_north_east(-3, 13, math.pi / 2, 15, 0)
    assert velocity.forward == pytest.approx(13)
    assert velocity.right == pytest.approx(3)
    assert velocity.estimate_wind(0) == pytest.approx((-2, 3))


@pytest.mark.parametrize("knots", [((0, 0, 1), (0, 2, 3)), ((1, math.inf, 0),)])
def test_invalid_samples(knots):
    with pytest.raises(ValueError):
        WindProfile(knots=knots)


def test_variable_wind_reverses_and_combines_with_gust():
    wind = WindProfile(knots=((1, 2, -3), (3, -4, 3)), gust_right_mps=2, start_s=1, duration_s=2)
    assert wind.at(0) == (2, -3)
    assert wind.at(2) == pytest.approx((-1, 2))
    assert wind.at(4) == (-4, 3)


def test_ground_prediction_signs_and_invalid_input():
    estimator = StateEstimator()
    estimator.initialize(NavigationState(100, 0, 10, 0))
    motion = MotionMeasurement(15, 0, 0)
    estimator.predict(motion, 0.1, ground_velocity=(12, -3))
    assert estimator.state.as_array() == pytest.approx((98.8, -0.3, 10, 0))
    with pytest.raises(ValueError):
        estimator.predict(motion, 0.1, ground_velocity=(math.nan, 0))


@pytest.mark.parametrize("speed", [-3, 0, 3])
def test_along_wind_height(speed):
    run = run_approach(scenario_state("centered"), "ground_truth",
                       wind=WindProfile(speed), compensate_wind=True)
    assert run.termination is Termination.THRESHOLD_REACHED
    assert abs(run.samples[-1].truth.altitude_m - 2) <= 0.75


@pytest.mark.parametrize("right", [-3, 3])
def test_crabbed_approach_keeps_contact_heading_constraint(right):
    run = run_approach(scenario_state("centered"), "ground_truth",
                       wind=WindProfile(right_mps=right), compensate_wind=True)
    assert abs(run.samples[-1].truth.cross_track_m) < 1
    assert run.samples[-1].truth.yaw_deg * right < 0
    landing = run_terminal_landing(run)
    assert landing.outcome is LandingOutcome.TOUCHDOWN_LIMIT_EXCEEDED
    assert "heading" in landing.reason


def test_infeasible_wind_stops_before_command():
    run = run_approach(scenario_state("centered"), "ground_truth",
                       wind=WindProfile(right_mps=16), compensate_wind=True)
    assert run.termination is Termination.INFEASIBLE_PATH
    assert run.samples[0].command is None


def test_combined_tailwind_converges_with_ground_speed_scaled_feedback():
    run = run_approach(scenario_state("combined"), "ground_truth",
                       wind=WindProfile(along_mps=3), compensate_wind=True)
    assert run.termination is Termination.THRESHOLD_REACHED
    assert abs(run.samples[-1].truth.altitude_m - 2) <= 0.75


def test_future_wind_reversal_cannot_change_earlier_commands():
    initial = scenario_state("centered")
    steady = WindProfile(right_mps=2)
    reversing = WindProfile(knots=((0, 0, 2), (2, 0, 2), (3, -1, -3)))
    runs = [
        run_approach(initial, "ground_truth", wind=profile, compensate_wind=True, max_time=4)
        for profile in (steady, reversing)
    ]
    assert [s.command for s in runs[0].samples[:41]] == [s.command for s in runs[1].samples[:41]]
    assert runs[0].samples[60].command != runs[1].samples[60].command


def test_invalid_velocity_rejected():
    with pytest.raises(ValueError):
        VelocityMeasurement(math.nan, 0, 15, 0)


def test_filtered_prediction_uses_previous_ground_measurement():
    run = run_approach(scenario_state("centered"), "filtered_vision",
                       wind=WindProfile(-3, 2), compensate_wind=True, max_time=0.1)
    first, predicted, _ = run.samples
    assert predicted.navigation.distance == pytest.approx(first.navigation.distance - 0.6)
    assert predicted.navigation.cross_track == pytest.approx(first.navigation.cross_track + 0.1)


def test_near_plane_frame_is_logged_as_missing(monkeypatch):
    from camera.onboard_camera import OnboardCamera

    def unavailable(self, state):
        raise ValueError("Runway crosses camera near plane")

    monkeypatch.setattr(OnboardCamera, "capture", unavailable)
    run = run_approach(scenario_state("centered"), "filtered_vision", compensate_wind=True)
    assert run.termination is Termination.NAVIGATION_UNAVAILABLE
    assert run.samples[0].perception_reason == "Runway crosses camera near plane"
    assert run.samples[0].raw_pose is None
