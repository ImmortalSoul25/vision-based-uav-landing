import cv2
import numpy as np
import pytest

from perception.line_detection import (
    detect_line_segments,
    line_properties
)

from perception.line_filtering import (
    apply_roi,
    filter_segments
)

from perception.runway_detection import (
    segment_to_line,
    x_at_y,
    select_runway_pair,
    detect_runway
)


def test_empty_edge_map():

    edges = np.zeros(
        (200, 200),
        dtype=np.uint8
    )

    lines = detect_line_segments(edges)

    assert lines.shape == (0, 4)


def test_line_length():

    properties = line_properties(
        [0, 0, 3, 4]
    )

    assert properties["length"] == pytest.approx(5)


def test_horizontal_angle():

    properties = line_properties(
        [0, 10, 100, 10]
    )

    assert properties["angle"] == pytest.approx(0)


def test_vertical_angle():

    properties = line_properties(
        [10, 0, 10, 100]
    )

    assert abs(properties["angle"]) == pytest.approx(90)


def test_endpoint_order_invariance():

    first = line_properties([0, 0, 30, 40])
    second = line_properties([30, 40, 0, 0])

    assert first["angle"] == pytest.approx(
        second["angle"]
    )


def test_vertical_line_detection():

    edges = np.zeros(
        (200, 200),
        dtype=np.uint8
    )

    cv2.line(
        edges,
        (100, 20),
        (100, 180),
        255,
        1
    )

    lines = detect_line_segments(edges)

    assert len(lines) > 0

    assert any(
        abs(line[0] - 100) <= 2
        and abs(line[2] - 100) <= 2
        for line in lines
    )


def test_roi():

    edges = np.full(
        (100, 200),
        255,
        dtype=np.uint8
    )

    masked = apply_roi(
        edges,
        top_fraction=0.2
    )

    assert np.all(masked[:20] == 0)
    assert np.all(masked[20:] == 255)


def test_horizontal_line_rejected():

    lines = np.array([
        [0, 50, 100, 50],
        [50, 0, 50, 100]
    ])

    filtered = filter_segments(
        lines,
        (200, 200)
    )

    assert len(filtered) == 1

    assert np.array_equal(
        filtered[0],
        [50, 0, 50, 100]
    )


def test_vertical_line_representation():

    line = segment_to_line(
        [50, 0, 50, 100]
    )

    assert line["a"] == pytest.approx(0)
    assert line["b"] == pytest.approx(50)

    assert x_at_y(line, 75) == pytest.approx(50)


def test_runway_pair_selection():

    lines = np.array([
        [590, 220, 200, 680],
        [690, 220, 1080, 680]
    ])

    runway = select_runway_pair(
        lines,
        (720, 1280)
    )

    assert runway is not None

    assert runway["near_width"] > runway["far_width"]


def test_same_slope_sign_pair():

    lines = np.array([
        [100, 200, 200, 700],
        [150, 200, 500, 700]
    ])

    runway = select_runway_pair(
        lines,
        (720, 1280)
    )

    assert runway is not None

    assert runway["left"]["a"] > 0
    assert runway["right"]["a"] > 0


def test_parallel_pair_rejected():

    lines = np.array([
        [100, 100, 100, 700],
        [500, 100, 500, 700]
    ])

    runway = select_runway_pair(
        lines,
        (720, 1280)
    )

    assert runway is None


def test_blank_image_no_runway():

    image = np.zeros(
        (720, 1280, 3),
        dtype=np.uint8
    )

    runway, debug = detect_runway(image)

    assert runway is None
