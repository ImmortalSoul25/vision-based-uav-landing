import cv2
import numpy as np
import pytest

from perception.runway_segmentation import (
    segment_runway
)

from perception.corner_detection import (
    order_runway_corners,
    detect_runway_corners,
    draw_detected_corners
)


EXPECTED_CORNERS = np.array([
    [280, 150],
    [360, 150],
    [500, 400],
    [140, 400]
], dtype=np.float64)


@pytest.fixture
def runway_image():

    image = np.zeros(
        (480, 640, 3),
        dtype=np.uint8
    )

    # Green background
    image[:] = (67, 125, 80)

    # Blue sky
    image[:100] = (203, 185, 151)

    # Grey runway
    cv2.fillConvexPoly(
        image,
        EXPECTED_CORNERS.astype(np.int32),
        (105, 105, 105)
    )

    return image


def test_mask_shape(runway_image):

    mask, _ = segment_runway(runway_image)

    assert mask.shape == (480, 640)


def test_mask_binary(runway_image):

    mask, _ = segment_runway(runway_image)

    assert set(np.unique(mask)).issubset(
        {0, 255}
    )


def test_runway_foreground(runway_image):

    mask, _ = segment_runway(runway_image)

    assert mask[250, 320] == 255


def test_grass_background(runway_image):

    mask, _ = segment_runway(runway_image)

    assert mask[300, 20] == 0


def test_sky_background(runway_image):

    mask, _ = segment_runway(runway_image)

    assert mask[20, 320] == 0


def test_corner_ordering():

    shuffled = EXPECTED_CORNERS[
        [2, 0, 3, 1]
    ]

    ordered = order_runway_corners(
        shuffled
    )

    assert np.allclose(
        ordered,
        EXPECTED_CORNERS
    )


def test_corner_detection(runway_image):

    result, _ = detect_runway_corners(
        runway_image
    )

    assert result is not None

    assert result["corners"].shape == (4, 2)


def test_corner_accuracy(runway_image):

    result, _ = detect_runway_corners(
        runway_image
    )

    assert result is not None

    errors = np.linalg.norm(
        result["corners"] - EXPECTED_CORNERS,
        axis=1
    )

    rmse = np.sqrt(
        np.mean(errors ** 2)
    )

    assert rmse < 2.0


def test_no_runway():

    image = np.zeros(
        (480, 640, 3),
        dtype=np.uint8
    )

    image[:] = (67, 125, 80)

    result, _ = detect_runway_corners(
        image
    )

    assert result is None


def test_clipped_runway_rejected():

    image = np.zeros(
        (480, 640, 3),
        dtype=np.uint8
    )

    image[:] = (67, 125, 80)

    points = np.array([
        [280, 150],
        [360, 150],
        [600, 479],
        [40, 479]
    ], dtype=np.int32)

    cv2.fillConvexPoly(
        image,
        points,
        (105, 105, 105)
    )

    result, _ = detect_runway_corners(
        image
    )

    assert result is None


def test_invalid_saturation(runway_image):

    with pytest.raises(ValueError):

        segment_runway(
            runway_image,
            max_saturation=300
        )


def test_invalid_kernel(runway_image):

    with pytest.raises(ValueError):

        segment_runway(
            runway_image,
            kernel_size=4
        )


def test_input_not_modified(runway_image):

    original = runway_image.copy()

    result, _ = detect_runway_corners(
        runway_image
    )

    draw_detected_corners(
        runway_image,
        result
    )

    assert np.array_equal(
        runway_image,
        original
    )