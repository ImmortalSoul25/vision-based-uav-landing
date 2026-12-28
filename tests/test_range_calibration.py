"""Range calibration domain, uncertainty scaling and raw observation retention."""

import math

import pytest

from estimation.kalman_estimator import KalmanConfig, KalmanEstimator
from estimation.range_calibration import correct_distance, distance_std
from estimation.state_estimator import NavigationState
from simulation.closed_loop_approach import run_approach, scenario_state
from simulation.evaluate_visibility import camera_renderer


@pytest.mark.parametrize("z", [math.nan, math.inf, -1, 0])
def test_invalid_range(z):
    with pytest.raises(ValueError):
        correct_distance(z)


def test_range_correction_and_domain():
    assert correct_distance(100) == pytest.approx(98.5769134645)
    assert correct_distance(9) == 9
    assert correct_distance(170) == 170
    assert distance_std(25) < distance_std(75) < distance_std(130)


def test_uncertainty_depends_on_distance_and_age():
    def variance(z, age):
        estimator = KalmanEstimator(KalmanConfig(range_noise=True))
        estimator.correct(NavigationState(z, 0, 15, 0), age_s=age)
        return estimator.variance[0]

    assert variance(25, 0) < variance(130, 0)
    assert variance(75, 0.1) > variance(75, 0)


def test_wrong_camera_rejected():
    with pytest.raises(ValueError, match="90 degree"):
        run_approach(scenario_state("centered"), "filtered_vision", renderer=camera_renderer(70),
                     calibrate_distance=True, max_time=0.05)


def test_raw_pose_stays_uncorrected_in_logs():
    run = run_approach(scenario_state("centered"), "filtered_vision", renderer=camera_renderer(90),
                       calibrate_distance=True, max_time=0.05)
    first = run.samples[0]
    assert first.raw_pose.distance > first.navigation.distance
    assert first.navigation.distance == pytest.approx(correct_distance(first.raw_pose.distance))
