"""Integration and failure checks for the simulated navigation feedback loop."""

import math

import numpy as np
import pytest

from dynamics.aircraft_state import AircraftState
from estimation.state_estimator import EstimatorConfig, EstimatorStatus
from guidance.test_guidance import simulate
from perception.hybrid_perception import PerceptionMode, PerceptionResult
from simulation.closed_loop_approach import (
    NavigationMode, Termination, run_approach, scenario_state,
)
from simulation.compare_closed_loop import summarize
from guidance.controller import GuidanceConfig


def pose(distance=150.0, cross=4.0, altitude=14.0, yaw=2.0):
    return PerceptionResult(PerceptionMode.FULL_POSE, pose={
        "distance_to_threshold_m": distance, "cross_track_error_m": cross,
        "altitude_m": altitude, "yaw_deg": yaw,
        "roll_deg": 0.0, "pitch_deg": 0.0, "reprojection_rmse_px": 0.1,
    })


def scripted_perception(*results):
    frames = iter(results)

    def process(image):
        assert image.shape == (720, 1280, 3)
        assert image.dtype == np.uint8
        return next(frames), {}

    return process


@pytest.mark.parametrize("scenario", ["centered", "combined", "too_high"])
def test_truth_matches_legacy_baseline(scenario):
    run = run_approach(scenario_state(scenario), NavigationMode.GROUND_TRUTH)
    _, final, status, time = simulate(scenario)
    assert run.termination.value == status
    assert run.samples[-1].time_s == pytest.approx(time)
    np.testing.assert_allclose(run.samples[-1].truth.to_vector(), final.to_vector())
    assert run.samples[-1].command is None
    assert summarize(run, GuidanceConfig(), time)["threshold_criteria_met"] == (scenario != "too_high")


@pytest.mark.parametrize("mode", [NavigationMode.RAW_VISION, NavigationMode.FILTERED_VISION])
def test_vision_command_and_next_aircraft_state_follow_visual_pose(mode):
    initial = scenario_state("centered")
    right = run_approach(initial, mode, max_time=0.1, process_image=scripted_perception(pose()))
    left = run_approach(initial, mode, max_time=0.1, process_image=scripted_perception(pose(cross=-4, yaw=-2)))
    first, middle, last = right.samples
    expected_bank = 1.5 * (math.degrees(math.atan2(-4, 40)) - 2)
    assert first.command.roll_deg == pytest.approx(expected_bank)
    assert first.navigation.altitude == 14
    assert middle.raw_pose is None
    assert middle.observation_age_s == pytest.approx(0.05)
    if mode is NavigationMode.RAW_VISION:
        assert middle.navigation == first.navigation
        assert middle.command == first.command
    else:
        assert middle.estimator_status is EstimatorStatus.PREDICTING
        assert middle.navigation.distance < first.navigation.distance
    assert last.truth.cross_track_m < 0 < left.samples[-1].truth.cross_track_m
    assert initial.cross_track_m == 0


@pytest.mark.parametrize("result", [
    PerceptionResult(PerceptionMode.GEOMETRY_ONLY),
    PerceptionResult(PerceptionMode.LOST),
    pose(distance=float("nan")),
    pose(altitude=-1),
    PerceptionResult(PerceptionMode.FULL_POSE, pose={"yaw_deg": 0}),
])
def test_unusable_first_frame_stops_both_vision_modes(result):
    for mode in (NavigationMode.RAW_VISION, NavigationMode.FILTERED_VISION):
        run = run_approach(
            scenario_state("centered"), mode, process_image=scripted_perception(result),
        )
        assert run.termination is Termination.NAVIGATION_UNAVAILABLE
        assert len(run.samples) == 1
        assert run.samples[0].command is None


def test_raw_pose_expires_at_next_camera_slot():
    run = run_approach(
        scenario_state("centered"), "raw_vision", outage=(0.1, 1.0),
        process_image=scripted_perception(pose()),
    )
    final = run.samples[-1]
    assert run.termination is Termination.NAVIGATION_UNAVAILABLE
    assert final.time_s == pytest.approx(0.1)
    assert final.observation_age_s == pytest.approx(0.1)
    assert final.navigation is None and final.command is None
    assert final.perception_reason == "Simulated camera outage"


def test_filtered_rejects_outlier_and_stops_after_prediction_budget():
    run = run_approach(
        scenario_state("centered"), "filtered_vision", outage=(0.2, 2),
        estimator_config=EstimatorConfig(max_prediction_time=0.25),
        process_image=scripted_perception(pose(), pose(distance=120)),
    )
    rejected = run.samples[2]
    assert rejected.correction_accepted is False
    assert rejected.rejection_reason == "Innovation gate exceeded"
    assert rejected.navigation.distance > 145
    assert rejected.estimator_status is EstimatorStatus.PREDICTING
    assert run.samples[-2].observation_age_s == pytest.approx(0.25)
    assert run.samples[-2].command is not None
    final = run.samples[-1]
    assert final.time_s == pytest.approx(0.30)
    assert final.estimator_status is EstimatorStatus.UNRELIABLE
    assert final.navigation is None and final.command is None
    assert run.termination is Termination.NAVIGATION_UNAVAILABLE


def test_filtered_refuses_predicted_distance_past_threshold():
    run = run_approach(
        scenario_state("centered"), "filtered_vision",
        process_image=scripted_perception(pose(distance=0.1)),
    )
    assert run.termination is Termination.INVALID_NAVIGATION
    assert run.samples[-1].navigation.distance < 0
    assert run.samples[-1].truth.distance_m > 0
    assert run.samples[-1].command is None


def test_filtered_default_one_second_prediction_boundary():
    run = run_approach(
        scenario_state("centered"), "filtered_vision", outage=(0.1, 2),
        process_image=scripted_perception(pose()),
    )
    assert run.samples[-2].time_s == pytest.approx(1.0)
    assert run.samples[-2].command is not None
    assert run.samples[-1].time_s == pytest.approx(1.05)
    assert run.termination is Termination.NAVIGATION_UNAVAILABLE


@pytest.mark.parametrize(("altitude", "expected"), [(0, Termination.GROUND_CONTACT), (2, Termination.THRESHOLD_REACHED)])
def test_terminal_truth_preempts_camera_and_guidance(altitude, expected):
    run = run_approach(AircraftState(distance_m=0, altitude_m=altitude), "raw_vision")
    assert run.termination is expected
    assert len(run.samples) == 1
    assert not run.samples[0].camera_due


@pytest.mark.parametrize("settings", [
    {"dt": 0}, {"dt": math.inf}, {"camera_stride": 0}, {"camera_stride": 1.5},
    {"max_time": math.nan}, {"outage": (2, 1)},
])
def test_invalid_configuration(settings):
    with pytest.raises(ValueError):
        run_approach(scenario_state("centered"), "ground_truth", **settings)


def test_real_camera_and_perception_feed_filtered_navigation():
    run = run_approach(scenario_state("combined"), "filtered_vision", max_time=0.15)
    assert run.termination is Termination.TIMEOUT
    assert [s.camera_due for s in run.samples] == [True, False, True, False]
    assert run.samples[0].correction_accepted
    assert run.samples[1].estimator_status is EstimatorStatus.PREDICTING
    assert run.samples[2].correction_accepted
    assert run.samples[-1].truth.distance_m < 150
