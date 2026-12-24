import numpy as np
import pytest

from perception.preprocessing import (
    to_grayscale,
    gaussian_smoothing
)

from perception.edge_detection import (
    detect_edges,
    calculate_gradients
)


def test_grayscale_shape():

    image = np.zeros(
        (100, 200, 3),
        dtype=np.uint8
    )

    gray = to_grayscale(image)

    assert gray.shape == (100, 200)


def test_grayscale_white():

    image = np.full(
        (10, 10, 3),
        255,
        dtype=np.uint8
    )

    gray = to_grayscale(image)

    assert np.all(gray == 255)


def test_invalid_kernel():

    gray = np.zeros(
        (100, 100),
        dtype=np.uint8
    )

    with pytest.raises(ValueError):
        gaussian_smoothing(
            gray,
            kernel_size=4
        )


def test_blur_uniform_image():

    gray = np.full(
        (100, 100),
        105,
        dtype=np.uint8
    )

    blurred = gaussian_smoothing(gray)

    assert np.array_equal(gray, blurred)


def test_uniform_image_no_edges():

    image = np.full(
        (100, 100, 3),
        105,
        dtype=np.uint8
    )

    edges, _ = detect_edges(image)

    assert np.count_nonzero(edges) == 0


def test_binary_edge_output():

    image = np.zeros(
        (100, 100),
        dtype=np.uint8
    )

    image[:, 50:] = 255

    edges, _ = detect_edges(image)

    assert set(np.unique(edges)).issubset(
        {0, 255}
    )


def test_vertical_edge_detection():

    image = np.zeros(
        (100, 100),
        dtype=np.uint8
    )

    image[:, 50:] = 255

    edges, _ = detect_edges(image)

    ys, xs = np.where(edges > 0)

    assert len(xs) > 0

    # Detected edge should be near x = 50
    assert np.all(np.abs(xs - 50) <= 2)


def test_sobel_vertical_edge():

    image = np.zeros(
        (100, 100),
        dtype=np.uint8
    )

    image[:, 50:] = 255

    gx, gy, magnitude, direction = (
        calculate_gradients(image)
    )

    assert np.max(np.abs(gx)) > 0
    assert np.allclose(gy, 0)


def test_invalid_thresholds():

    image = np.zeros(
        (100, 100),
        dtype=np.uint8
    )

    with pytest.raises(ValueError):
        detect_edges(
            image,
            low_threshold=200,
            high_threshold=100
        )


def test_input_not_modified():

    image = np.zeros(
        (100, 100, 3),
        dtype=np.uint8
    )

    image[:, 50:] = 255

    original = image.copy()

    detect_edges(image)

    assert np.array_equal(image, original)
