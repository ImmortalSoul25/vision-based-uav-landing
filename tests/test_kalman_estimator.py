"""Numerical and reliability checks for the measured-velocity Kalman estimator."""

from dataclasses import replace
import math

import numpy as np
import pytest

from estimation.kalman_estimator import KalmanConfig, KalmanEstimator
from estimation.state_estimator import EstimatorStatus, MotionMeasurement, NavigationState
from simulation.closed_loop_approach import Termination, run_approach, scenario_state


POSE = NavigationState(150, 0, 15, 0)
MOTION = MotionMeasurement(15, 0, 0)


def initialized(**kwargs):
    estimator = KalmanEstimator(KalmanConfig(**kwargs))
    assert estimator.correct(POSE)
    return estimator


def predict(estimator, dt):
    estimator.predict(MOTION, dt, ground_velocity=(15, 0))


def test_diagonal_update_and_reset():
    estimator = initialized()
    predict(estimator, 0.1)
    expected = estimator.r + 0.1 * estimator.q
    np.testing.assert_allclose(estimator.variance, expected)
    assert estimator.correct(replace(POSE, distance=148.5, cross_track=0.1))
    gain = expected / (expected + estimator.r)
    assert estimator.state.cross_track == pytest.approx(gain[1] * 0.1)
    np.testing.assert_allclose(estimator.variance, (1 - gain) * expected)
    estimator.reset()
    assert not estimator.initialized and estimator.gain is None
    assert estimator.pending is None


def test_wrapped_yaw_innovation():
    estimator = KalmanEstimator(KalmanConfig())
    estimator.correct(replace(POSE, yaw=math.radians(179.8)))
    assert estimator.correct(replace(POSE, yaw=math.radians(-179.8)))
    assert math.degrees(estimator.last_innovation[3]) == pytest.approx(0.4)


def test_rejection_preserves_prediction_and_age():
    estimator = initialized()
    predict(estimator, 0.1)
    before = estimator.variance.copy()
    assert not estimator.correct(replace(POSE, cross_track=8))
    assert estimator.nis > estimator.settings.nis_limit
    np.testing.assert_array_equal(before, estimator.variance)
    assert estimator.time_since_update == 0.1


def test_delayed_update_gets_lower_gain():
    fresh, delayed = initialized(), initialized()
    for estimator, age in ((fresh, 0), (delayed, 0.1)):
        predict(estimator, 0.2)
        assert estimator.correct(replace(POSE, distance=147), age_s=age)
    assert np.all(delayed.gain < fresh.gain)
    assert delayed.time_since_update == 0.1


def test_confirmation_uses_distinct_capture_times():
    estimator = initialized()
    predict(estimator, 0.6)
    assert not estimator.correct(replace(POSE, distance=141), age_s=0.1)
    assert estimator.pending is not None and estimator.rejected_measurements == 0
    assert estimator.time_since_update == 0.6
    predict(estimator, 0.1)
    assert estimator.correct(replace(POSE, distance=139.5), age_s=0.1)
    assert estimator.status is EstimatorStatus.TRACKING
    assert estimator.pending is None


def test_conflicting_confirmations_rejected():
    estimator = initialized()
    predict(estimator, 0.5)
    assert not estimator.correct(replace(POSE, distance=142.5, cross_track=0.9))
    predict(estimator, 0.1)
    assert not estimator.correct(replace(POSE, distance=141, cross_track=-0.9))
    assert estimator.last_rejection_reason == "Inconsistent confirmation"


def test_deadline_prevents_restart():
    estimator = initialized()
    predict(estimator, 1.05)
    assert not estimator.correct(replace(POSE, distance=134.25))
    assert estimator.status is EstimatorStatus.UNRELIABLE


def test_older_pose_cannot_replace_newer_correction():
    estimator = initialized()
    predict(estimator, 0.1)
    assert not estimator.correct(POSE, age_s=0.2)
    assert estimator.time_since_update == pytest.approx(0.1)


def test_runner_stops_when_uncertainty_exceeds_limit():
    settings = KalmanConfig(max_std=(3, 0.251, 1, 1))
    run = run_approach(scenario_state("centered"), "filtered_vision", compensate_wind=True,
                       kalman=settings, max_time=0.2)
    assert run.termination is Termination.NAVIGATION_UNAVAILABLE
    assert run.samples[-1].command is None


@pytest.mark.parametrize("config", [{"pose_std": (1, 2)}, {"nis_limit": math.nan}, {"confirm_after_s": 0}])
def test_invalid_parameters(config):
    with pytest.raises(ValueError):
        KalmanConfig(**config)
