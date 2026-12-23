import numpy as np
import pytest

from simulation.runway_generator import generate_runway


def test_image_shape():
    image, _ = generate_runway()

    assert image.shape == (720, 1280, 3)


def test_image_dtype():
    image, _ = generate_runway()

    assert image.dtype == np.uint8


def test_runway_corners():
    _, gt = generate_runway()

    assert gt["corners"]["top_left"] == [470, 40]
    assert gt["corners"]["top_right"] == [810, 40]
    assert gt["corners"]["bottom_left"] == [470, 680]
    assert gt["corners"]["bottom_right"] == [810, 680]


def test_runway_center():
    _, gt = generate_runway()

    assert gt["runway_center"] == [640, 360]


def test_background_color():
    image, _ = generate_runway()

    assert np.array_equal(
        image[0, 0],
        [67, 125, 80]
    )


def test_runway_surface():
    image, _ = generate_runway()

    assert np.array_equal(
        image[360, 550],
        [105, 105, 105]
    )


def test_edge_marking():
    image, _ = generate_runway()

    assert np.array_equal(
        image[360, 485],
        [255, 255, 255]
    )


def test_custom_dimensions():
    image, gt = generate_runway(
        runway_width=280,
        runway_length=600
    )

    assert image.shape == (720, 1280, 3)
    assert gt["corners"]["top_left"] == [500, 60]


def test_invalid_dimensions():
    with pytest.raises(ValueError):
        generate_runway(runway_width=2000)
