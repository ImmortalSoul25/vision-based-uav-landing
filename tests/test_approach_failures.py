"""Exercise deterministic failures and recovery on the existing feedback loop."""

import numpy as np
import pytest

from camera.onboard_camera import OnboardCamera
from estimation.state_estimator import EstimatorConfig, EstimatorStatus
from perception.hybrid_perception import PerceptionMode, PerceptionResult
from simulation.closed_loop_approach import Termination, run_approach, scenario_state
from simulation.evaluate_approach_failures import CASES, FaultCase, fault_metrics


def pose(distance=150, altitude=15):
    return PerceptionResult(PerceptionMode.FULL_POSE, pose={
        "distance_to_threshold_m": distance,
        "cross_track_error_m": 0.0,
        "altitude_m": altitude,
        "yaw_deg": 0.0,
        "roll_deg": 0.0,
        "pitch_deg": 0.0,
        "reprojection_rmse_px": 0.1,
    })


@pytest.fixture(autouse=True)
def stub_camera_pixels(monkeypatch):
    """Keep the feedback and timing tests independent of rendering cost."""
    monkeypatch.setattr(
        OnboardCamera, "capture", lambda self, state: np.zeros((1, 1, 3), dtype=np.uint8),
    )


def simulated_case(case, mode="filtered_vision", **settings):
    observations = iter(pose(150 - slot * 1.5, 15 - slot * 0.13) for slot in range(42))
    return run_approach(
        scenario_state("centered"), mode, max_time=4.2,
        process_image=lambda image: (next(observations), {}),
        measurement_fault=case.apply, **settings,
    )


def test_fault_injection_copies_pose_and_preserves_non_pose_results():
    original = pose()
    biased, label = CASES["large_outlier"].apply(30, original)
    assert label == "cross_track_bias"
    assert biased.pose["cross_track_error_m"] == 8
    assert original.pose["cross_track_error_m"] == 0
    geometry = PerceptionResult(PerceptionMode.GEOMETRY_ONLY)
    assert CASES["large_outlier"].apply(30, geometry) == (geometry, "bias_skipped_no_pose")


@pytest.mark.parametrize(("case", "drops", "recovery_time"), [
    ("intermittent", 3, 3.5), ("short_loss", 6, 3.6),
])
def test_filter_predicts_through_drops_and_cleans_up_on_recovery(case, drops, recovery_time):
    run = simulated_case(CASES[case])
    assert run.termination is Termination.TIMEOUT
    dropped = [s for s in run.samples if s.measurement_fault == "drop"]
    assert len(dropped) == drops
    assert all(s.estimator_status is EstimatorStatus.PREDICTING for s in dropped)
    assert all(s.command is not None and s.raw_pose is None for s in dropped)
    assert fault_metrics(run)["first_clean_correction_after_fault_s"] == pytest.approx(recovery_time)


def test_raw_stops_and_truth_mode_ignores_faults():
    raw = simulated_case(CASES["intermittent"], "raw_vision")
    assert raw.termination is Termination.NAVIGATION_UNAVAILABLE
    assert raw.samples[-1].time_s == pytest.approx(3.0)
    truth = simulated_case(CASES["intermittent"], "ground_truth")
    assert truth.termination is Termination.TIMEOUT
    assert all(not sample.measurement_fault for sample in truth.samples)


@pytest.mark.parametrize(("case", "accepted", "navigation_cross_track"), [
    ("large_outlier", False, 0.0), ("plausible_bias", True, 0.42),
])
def test_filter_gate_limits_large_outlier_but_applies_plausible_bias(case, accepted, navigation_cross_track):
    run = simulated_case(CASES[case])
    sample = run.samples[60]
    assert sample.correction_accepted is accepted
    assert sample.navigation.cross_track == pytest.approx(navigation_cross_track)
    assert fault_metrics(run)["bias_accepted_by_filter"] is accepted
    assert fault_metrics(run)["first_clean_correction_after_fault_s"] == pytest.approx(3.1)


@pytest.mark.parametrize(("prediction_limit", "accepted"), [(0.2, True), (0.15, None)])
def test_return_at_deadline_is_allowed_and_return_after_deadline_cannot_restart(
    prediction_limit, accepted,
):
    run = simulated_case(
        FaultCase(dropped_slots=(1,)),
        estimator_config=EstimatorConfig(max_prediction_time=prediction_limit),
    )
    sample = run.samples[4]
    assert sample.time_s == pytest.approx(0.2)
    assert sample.raw_pose is not None
    assert sample.correction_accepted is accepted
    if accepted:
        assert sample.command is not None
        assert sample.observation_age_s == 0
    else:
        assert sample.command is None
        assert sample.observation_age_s == pytest.approx(0.2)
        assert run.termination is Termination.NAVIGATION_UNAVAILABLE
        assert sample is run.samples[-1]
