import numpy as np
import pytest

from simulation.perception_metrics import (
    calculate_error_metrics,
    calculate_angular_error,
    calculate_availability
)


def test_perfect_estimation():

    metrics = calculate_error_metrics(
        [1, 2, 3],
        [1, 2, 3]
    )

    assert metrics["rmse"] == 0
    assert metrics["mae"] == 0
    assert metrics["bias"] == 0


def test_constant_bias():

    metrics = calculate_error_metrics(
        [1, 2, 3],
        [3, 4, 5]
    )

    assert metrics["bias"] == 2
    assert metrics["rmse"] == 2
    assert metrics["std"] == 0


def test_rmse():

    metrics = calculate_error_metrics(
        [0, 0],
        [3, 4]
    )

    assert metrics["rmse"] == pytest.approx(
        np.sqrt(12.5)
    )


def test_mae():

    metrics = calculate_error_metrics(
        [0, 0],
        [-2, 4]
    )

    assert metrics["mae"] == 3


def test_missing_estimates():

    metrics = calculate_error_metrics(
        [1, 2, 3],
        [1, np.nan, 4]
    )

    assert metrics["count"] == 2
    assert metrics["mae"] == 0.5


def test_all_missing():

    metrics = calculate_error_metrics(
        [1, 2],
        [np.nan, np.nan]
    )

    assert metrics is None


def test_positive_angle_wrap():

    error = calculate_angular_error(
        [179],
        [-179]
    )

    assert error[0] == pytest.approx(2)


def test_negative_angle_wrap():

    error = calculate_angular_error(
        [-179],
        [179]
    )

    assert error[0] == pytest.approx(-2)


def test_availability():

    records = [
        {"mode": "FULL_POSE"},
        {"mode": "FULL_POSE"},
        {"mode": "GEOMETRY_ONLY"},
        {"mode": "LOST"}
    ]

    result = calculate_availability(
        records
    )

    assert result["pose_availability"] == 0.5

    assert (
        result["detection_availability"]
        == 0.75
    )


def test_empty_records():

    with pytest.raises(ValueError):

        calculate_availability([])