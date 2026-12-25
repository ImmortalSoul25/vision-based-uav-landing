
import numpy as np
import pytest

from estimation.state_estimator import (
    StateEstimator,
    NavigationState,
    EstimatorStatus
)

from perception.hybrid_perception import (
    PerceptionResult,
    PerceptionMode
)

from simulation.evaluate_dynamic_estimation import (
    perception_to_measurement,
    create_motion_measurement,
    add_estimator_record,
    calculate_errors,
    rmse
)


def make_pose_result():

    return PerceptionResult(
        mode=PerceptionMode.FULL_POSE,
        pose={
            "distance_to_threshold_m": 100.0,
            "cross_track_error_m": 5.0,
            "altitude_m": 10.0,
            "yaw_deg": 15.0
        }
    )


def make_row(t=0.0, yaw=0.0):

    return {
        "time": t,
        "airspeed": 15.0,
        "gamma": -5.0,
        "yaw": yaw
    }


def test_pose_conversion():

    measurement = perception_to_measurement(
        make_pose_result()
    )

    assert measurement.distance == 100.0
    assert measurement.cross_track == 5.0
    assert measurement.altitude == 10.0


def test_yaw_conversion():

    measurement = perception_to_measurement(
        make_pose_result()
    )

    assert measurement.yaw == pytest.approx(
        np.deg2rad(15)
    )


def test_geometry_only():

    result = PerceptionResult(
        mode=PerceptionMode.GEOMETRY_ONLY,
        geometry={}
    )

    assert perception_to_measurement(result) is None


def test_lost_detection():

    result = PerceptionResult(
        mode=PerceptionMode.LOST
    )

    assert perception_to_measurement(result) is None


def test_motion_conversion():

    previous = make_row(0.0, 0.0)
    current = make_row(0.1, 2.0)

    motion = create_motion_measurement(
        previous, current
    )

    assert motion.airspeed == 15.0

    assert motion.gamma == pytest.approx(
        np.deg2rad(-5)
    )

    assert motion.yaw_rate == pytest.approx(
        np.deg2rad(20)
    )


def test_yaw_rate_wrapping():

    previous = make_row(0.0, 179.0)
    current = make_row(0.05, -179.0)

    motion = create_motion_measurement(
        previous, current
    )

    assert motion.yaw_rate == pytest.approx(
        np.deg2rad(40)
    )


def test_invalid_telemetry_interval():

    with pytest.raises(ValueError):

        create_motion_measurement(
            make_row(0.0),
            make_row(0.0)
        )


def test_linear_error():

    errors = calculate_errors(
        [10, 20],
        [12, 19],
        "distance"
    )

    assert np.allclose(errors, [2, -1])


def test_angular_error():

    errors = calculate_errors(
        [179],
        [-179],
        "yaw"
    )

    assert errors[0] == pytest.approx(2)


def test_rmse():

    assert rmse([3, 4]) == pytest.approx(
        np.sqrt(12.5)
    )


def test_rmse_missing_values():

    assert rmse([3, np.nan, 4]) == pytest.approx(
        np.sqrt(12.5)
    )


def test_empty_rmse():

    assert np.isnan(rmse([]))


def test_uninitialized_record():

    estimator = StateEstimator()

    record = add_estimator_record(
        {"total_ms": 50.0},
        estimator,
        None,
        0.1
    )

    assert np.isnan(record["filtered_distance"])

    assert (
        record["estimator_status"]
        == "UNINITIALIZED"
    )


def test_initialized_record():

    estimator = StateEstimator()

    estimator.correct(
        NavigationState(
            distance=100,
            cross_track=5,
            altitude=10,
            yaw=np.deg2rad(15)
        )
    )

    record = add_estimator_record(
        {"total_ms": 50.0},
        estimator,
        True,
        0.1
    )

    assert record["filtered_distance"] == 100

    assert record["filtered_yaw"] == pytest.approx(15)

    assert record["estimator_status"] == "TRACKING"

    assert record["total_ms"] == pytest.approx(50.1)


def test_prediction_between_camera_frames():

    estimator = StateEstimator()

    estimator.correct(
        NavigationState(
            distance=100,
            cross_track=0,
            altitude=10,
            yaw=0
        )
    )

    motion = create_motion_measurement(
        make_row(0.0),
        make_row(0.05)
    )

    estimator.predict(motion, 0.05)
    estimator.predict(motion, 0.05)

    assert estimator.time_since_update == pytest.approx(
        0.1
    )

    assert estimator.status == EstimatorStatus.PREDICTING

    expected_distance = (
        100 - 15 * np.cos(np.deg2rad(-5)) * 0.1
    )

    assert estimator.state.distance == pytest.approx(
        expected_distance
    )
