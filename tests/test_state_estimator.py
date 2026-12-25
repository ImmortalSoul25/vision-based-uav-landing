import numpy as np
import pytest

from estimation.state_estimator import (
    NavigationState,
    MotionMeasurement,
    StateEstimator,
    EstimatorConfig,
    EstimatorStatus,
    wrap_angle
)


def create_estimator():

    estimator = StateEstimator()

    estimator.initialize(
        NavigationState(
            distance=150,
            cross_track=0,
            altitude=15,
            yaw=0
        )
    )

    return estimator


def test_initial_status():

    estimator = StateEstimator()

    assert not estimator.initialized

    assert estimator.state is None

    assert (
        estimator.status
        == EstimatorStatus.UNINITIALIZED
    )


def test_initialization():

    estimator = create_estimator()

    assert estimator.initialized

    assert estimator.state.distance == 150

    assert (
        estimator.status
        == EstimatorStatus.TRACKING
    )


def test_forward_prediction():

    estimator = create_estimator()

    estimator.predict(
        MotionMeasurement(15, 0, 0),
        dt=0.1
    )

    assert estimator.state.distance == (
        pytest.approx(148.5)
    )


def test_level_flight():

    estimator = create_estimator()

    estimator.predict(
        MotionMeasurement(15, 0, 0),
        dt=0.1
    )

    assert estimator.state.altitude == (
        pytest.approx(15)
    )


def test_descent():

    estimator = create_estimator()

    gamma = np.deg2rad(-5)

    estimator.predict(
        MotionMeasurement(15, gamma, 0),
        dt=0.1
    )

    expected = (
        15 + 15 * np.sin(gamma) * 0.1
    )

    assert estimator.state.altitude == (
        pytest.approx(expected)
    )


def test_positive_heading():

    estimator = StateEstimator()

    estimator.initialize(
        NavigationState(
            150, 0, 15,
            np.deg2rad(10)
        )
    )

    estimator.predict(
        MotionMeasurement(15, 0, 0),
        dt=0.1
    )

    assert estimator.state.cross_track > 0


def test_negative_heading():

    estimator = StateEstimator()

    estimator.initialize(
        NavigationState(
            150, 0, 15,
            np.deg2rad(-10)
        )
    )

    estimator.predict(
        MotionMeasurement(15, 0, 0),
        dt=0.1
    )

    assert estimator.state.cross_track < 0


def test_yaw_prediction():

    estimator = create_estimator()

    estimator.predict(
        MotionMeasurement(
            15, 0,
            np.deg2rad(10)
        ),
        dt=0.1
    )

    assert np.rad2deg(
        estimator.state.yaw
    ) == pytest.approx(1.0)


def test_measurement_correction():

    estimator = create_estimator()

    accepted = estimator.correct(
        NavigationState(
            150, 1, 15, 0
        )
    )

    assert accepted

    assert estimator.state.cross_track == (
        pytest.approx(0.35)
    )


def test_outlier_rejection():

    estimator = create_estimator()

    accepted = estimator.correct(
        NavigationState(
            150, 20, 15, 0
        )
    )

    assert not accepted

    assert estimator.state.cross_track == 0

    assert estimator.rejected_measurements == 1


def test_short_outage():

    estimator = create_estimator()

    estimator.predict(
        MotionMeasurement(15, 0, 0),
        dt=0.5
    )

    assert (
        estimator.status
        == EstimatorStatus.PREDICTING
    )

    assert estimator.time_since_update == (
        pytest.approx(0.5)
    )


def test_long_outage():

    estimator = create_estimator()

    estimator.predict(
        MotionMeasurement(15, 0, 0),
        dt=1.2
    )

    assert (
        estimator.status
        == EstimatorStatus.UNRELIABLE
    )


def test_recovery():

    estimator = create_estimator()

    estimator.predict(
        MotionMeasurement(15, 0, 0),
        dt=1.2
    )

    accepted = estimator.correct(
        NavigationState(
            132, 0, 15, 0
        )
    )

    assert accepted

    assert estimator.time_since_update == 0

    assert (
        estimator.status
        == EstimatorStatus.TRACKING
    )


def test_rejection_does_not_reset_timer():

    estimator = create_estimator()

    estimator.predict(
        MotionMeasurement(15, 0, 0),
        dt=0.5
    )

    estimator.correct(
        NavigationState(
            150, 50, 15, 0
        )
    )

    assert estimator.time_since_update == (
        pytest.approx(0.5)
    )


def test_angle_wrapping():

    difference = wrap_angle(
        np.deg2rad(-179 - 179)
    )

    assert np.rad2deg(difference) == (
        pytest.approx(2)
    )


def test_heading_correction_wrap():

    estimator = StateEstimator()

    estimator.initialize(
        NavigationState(
            150, 0, 15,
            np.deg2rad(179)
        )
    )

    accepted = estimator.correct(
        NavigationState(
            150, 0, 15,
            np.deg2rad(-179)
        )
    )

    assert accepted

    assert abs(
        np.rad2deg(estimator.state.yaw)
    ) == pytest.approx(180)


def test_invalid_measurement():

    estimator = create_estimator()

    accepted = estimator.correct(
        NavigationState(
            np.nan, 0, 15, 0
        )
    )

    assert not accepted


def test_invalid_dt():

    estimator = create_estimator()

    with pytest.raises(ValueError):

        estimator.predict(
            MotionMeasurement(15, 0, 0),
            dt=0
        )


def test_invalid_gain():

    with pytest.raises(ValueError):

        StateEstimator(
            EstimatorConfig(
                distance_gain=1.5
            )
        )


def test_invalid_airspeed():

    estimator = create_estimator()

    with pytest.raises(ValueError):

        estimator.predict(
            MotionMeasurement(-15, 0, 0),
            dt=0.1
        )


def test_prediction_before_initialization():

    estimator = StateEstimator()

    result = estimator.predict(
        MotionMeasurement(15, 0, 0),
        dt=0.1
    )

    assert result is None

    assert (
        estimator.status
        == EstimatorStatus.UNINITIALIZED
    )


def test_reset():

    estimator = create_estimator()

    estimator.reset()

    assert estimator.state is None

    assert estimator.accepted_measurements == 0

    assert estimator.rejected_measurements == 0