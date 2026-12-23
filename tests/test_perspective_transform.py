import cv2
import numpy as np
import pytest

from simulation.runway_generator import generate_runway

from simulation.perspective_transform import (
    apply_perspective,
    transform_points,
    draw_ground_truth,
    CORNER_ORDER
)


DST_POINTS = np.float32([
    [590, 220],
    [690, 220],
    [1080, 680],
    [200, 680]
])


def test_output_shape():
    image, gt = generate_runway()

    warped, _, _ = apply_perspective(
        image, gt, DST_POINTS
    )

    assert warped.shape == image.shape


def test_homography_shape():
    image, gt = generate_runway()

    _, _, H = apply_perspective(
        image, gt, DST_POINTS
    )

    assert H.shape == (3, 3)
    assert np.linalg.matrix_rank(H) == 3


def test_corner_mapping():
    image, gt = generate_runway()

    _, warped_gt, _ = apply_perspective(
        image, gt, DST_POINTS
    )

    actual = np.array([
        warped_gt["corners"][name]
        for name in CORNER_ORDER
    ])

    assert np.allclose(
        actual, DST_POINTS, atol=1e-3
    )


def test_identity_transform():
    image, gt = generate_runway()

    src = np.float32([
        gt["corners"][name]
        for name in CORNER_ORDER
    ])

    warped, _, H = apply_perspective(
        image, gt, src
    )

    assert np.allclose(
        H, np.eye(3), atol=1e-6
    )

    assert np.array_equal(image, warped)


def test_inverse_transform():
    image, gt = generate_runway()

    _, _, H = apply_perspective(
        image, gt, DST_POINTS
    )

    original = np.array([
        [470, 40],
        [640, 360],
        [810, 680]
    ])

    projected = transform_points(
        original, H
    )

    recovered = transform_points(
        projected,
        np.linalg.inv(H)
    )

    assert np.allclose(
        original, recovered, atol=1e-3
    )


def test_invalid_destination():
    image, gt = generate_runway()

    with pytest.raises(ValueError):
        apply_perspective(
            image,
            gt,
            [[100, 100], [200, 200]]
        )


def test_overlay_does_not_modify_image():
    image, gt = generate_runway()

    warped, warped_gt, _ = apply_perspective(
        image, gt, DST_POINTS
    )

    original = warped.copy()

    overlay = draw_ground_truth(
        warped, warped_gt
    )

    assert np.array_equal(warped, original)

    assert not np.array_equal(warped, overlay)
