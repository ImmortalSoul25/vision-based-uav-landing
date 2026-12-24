import numpy as np
import pytest

from perception.line_clustering import (
    angular_difference,
    point_line_distance,
    segments_to_points
)

from perception.line_fitting import (
    fit_line_tls,
    fit_line_ransac
)

from perception.runway_geometry import (
    line_intersection,
    estimate_centerline,
    estimate_alignment
)

from perception.refined_detector import (
    detect_runway_refined
)


def test_angular_difference():

    assert angular_difference(
        89, -89
    ) == pytest.approx(2)


def test_point_line_distance():

    line = {"a": 0, "b": 10}

    points = np.array([
        [10, 20],
        [15, 30],
        [7, 40]
    ])

    distances = point_line_distance(
        points, line
    )

    assert np.allclose(
        distances, [0, 5, 3]
    )


def test_segment_sampling():

    segments = np.array([
        [0, 0, 0, 100]
    ])

    points = segments_to_points(
        segments, spacing=10
    )

    assert len(points) == 11

    assert np.allclose(
        points[0], [0, 0]
    )

    assert np.allclose(
        points[-1], [0, 100]
    )


def test_tls_exact_line():

    ys = np.linspace(0, 100, 50)

    xs = 0.5 * ys + 20

    points = np.column_stack((xs, ys))

    line = fit_line_tls(points)

    assert line["a"] == pytest.approx(
        0.5, abs=1e-5
    )

    assert line["b"] == pytest.approx(
        20, abs=1e-4
    )


def test_ransac_with_outliers():

    rng = np.random.default_rng(42)

    ys = np.linspace(0, 100, 50)

    xs = (
        0.5 * ys + 20
        + rng.normal(0, 0.2, len(ys))
    )

    inliers = np.column_stack((xs, ys))

    outliers = np.array([
        [150, 20],
        [180, 40],
        [200, 60],
        [170, 80]
    ])

    points = np.vstack(
        (inliers, outliers)
    )

    line = fit_line_ransac(
        points,
        distance_threshold=1
    )

    assert line is not None

    assert line["a"] == pytest.approx(
        0.5, abs=0.02
    )

    assert line["b"] == pytest.approx(
        20, abs=0.5
    )

    assert line["inlier_ratio"] > 0.8


def test_line_intersection():

    left = {"a": -1, "b": 100}

    right = {"a": 1, "b": 0}

    point = line_intersection(left, right)

    assert np.allclose(
        point, [50, 50]
    )


def test_parallel_lines():

    left = {"a": 1, "b": 100}

    right = {"a": 1, "b": 200}

    assert line_intersection(
        left, right
    ) is None


def test_centerline():

    left = {"a": -1, "b": 300}

    right = {"a": 1, "b": 100}

    center = estimate_centerline(
        left, right
    )

    assert center["a"] == pytest.approx(0)

    assert center["b"] == pytest.approx(200)


def test_centered_alignment():

    left = {"a": -0.5, "b": 199.5}

    right = {"a": 0.5, "b": 199.5}

    result = estimate_alignment(
        left,
        right,
        (400, 400, 3)
    )

    assert result["lateral_error_px"] == pytest.approx(0)

    assert result["angular_error_deg"] == pytest.approx(0)


def test_positive_lateral_error():

    left = {"a": -0.5, "b": 249.5}

    right = {"a": 0.5, "b": 249.5}

    result = estimate_alignment(
        left,
        right,
        (400, 400, 3)
    )

    assert result["lateral_error_px"] == pytest.approx(50)

    assert result["normalized_error"] == pytest.approx(0.25)


def test_invalid_boundary_order():

    left = {"a": 0, "b": 300}

    right = {"a": 0, "b": 100}

    result = estimate_alignment(
        left,
        right,
        (400, 400, 3)
    )

    assert result is None


def test_blank_image():

    image = np.zeros(
        (400, 400, 3),
        dtype=np.uint8
    )

    result, debug = detect_runway_refined(image)

    assert result is None
