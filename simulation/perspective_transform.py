import cv2
import numpy as np
import json
from pathlib import Path

from simulation.runway_generator import generate_runway


CORNER_ORDER = [
    "top_left",
    "top_right",
    "bottom_right",
    "bottom_left"
]


def transform_points(points, H):
    """Transform a collection of 2D points."""

    points = np.asarray(
        points, dtype=np.float64
    ).reshape(-1, 1, 2)

    transformed = cv2.perspectiveTransform(
        points, H
    )

    return transformed.reshape(-1, 2)


def transform_ground_truth(ground_truth, H, output_size):
    """Transform runway geometry into the new image."""

    # Transform runway corners
    corners = [
        ground_truth["corners"][name]
        for name in CORNER_ORDER
    ]

    transformed_corners = transform_points(
        corners, H
    )

    # Store transformed geometry
    new_gt = {
        "image_size": {
            "width": output_size[0],
            "height": output_size[1]
        },

        "corners": {
            name: point.tolist()
            for name, point in zip(
                CORNER_ORDER,
                transformed_corners
            )
        }
    }

    # Transform edge markings and centreline
    for key in [
        "left_edge",
        "right_edge",
        "centreline"
    ]:
        new_gt[key] = transform_points(
            ground_truth[key], H
        ).tolist()

    # Transform runway centre
    new_gt["runway_center"] = transform_points(
        [ground_truth["runway_center"]],
        H
    )[0].tolist()

    return new_gt


def apply_perspective(
    image,
    ground_truth,
    dst_points,
    output_size=None
):
    """
    Warp a top-down runway image into a
    perspective view.

    Returns
    -------
    warped_image : np.ndarray
    warped_gt : dict
    H : np.ndarray
    """

    # 1. Determine output image dimensions
    if output_size is None:
        height, width = image.shape[:2]
        output_size = (width, height)

    # 2. Extract source corner coordinates
    src_points = np.float32([
        ground_truth["corners"][name]
        for name in CORNER_ORDER
    ])

    dst_points = np.asarray(
        dst_points, dtype=np.float32
    )

    # 3. Validate destination points
    if dst_points.shape != (4, 2):
        raise ValueError(
            "Expected four destination points"
        )

    if not np.isfinite(dst_points).all():
        raise ValueError(
            "Destination points must be finite"
        )

    if not cv2.isContourConvex(
        dst_points.reshape(-1, 1, 2)
    ):
        raise ValueError(
            "Destination must be a convex quadrilateral"
        )

    if cv2.contourArea(dst_points) < 1.0:
        raise ValueError(
            "Destination quadrilateral is too small"
        )

    # 4. Calculate homography
    H = cv2.getPerspectiveTransform(
        src_points, dst_points
    )

    # 5. Warp the original image
    warped_image = cv2.warpPerspective(
        image,
        H,
        output_size,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(67, 125, 80)
    )

    # 6. Transform ground-truth coordinates
    warped_gt = transform_ground_truth(
        ground_truth,
        H,
        output_size
    )

    return warped_image, warped_gt, H


def draw_ground_truth(image, ground_truth):
    """Draw geometry for debugging and evaluation."""

    # Copy so the original image remains unchanged
    overlay = image.copy()

    # Draw the runway surface outline
    corners = np.array([
        ground_truth["corners"][name]
        for name in CORNER_ORDER
    ])

    corners = np.rint(corners).astype(np.int32)

    cv2.polylines(
        overlay,
        [corners],
        isClosed=True,
        color=(0, 255, 255),
        thickness=2
    )

    # Draw true edge markings
    for key in ["left_edge", "right_edge"]:

        points = np.rint(
            ground_truth[key]
        ).astype(np.int32)

        cv2.line(
            overlay,
            tuple(points[0]),
            tuple(points[1]),
            (0, 255, 0),
            2
        )

    # Draw true centreline
    centreline = np.rint(
        ground_truth["centreline"]
    ).astype(np.int32)

    cv2.line(
        overlay,
        tuple(centreline[0]),
        tuple(centreline[1]),
        (0, 0, 255),
        2
    )

    return overlay


if __name__ == "__main__":

    # Generate original runway
    image, ground_truth = generate_runway()

    # Define desired perspective
    dst_points = np.float32([
        [590, 220],
        [690, 220],
        [1080, 680],
        [200, 680]
    ])

    # Apply perspective transformation
    warped, warped_gt, H = apply_perspective(
        image,
        ground_truth,
        dst_points
    )

    # Create debugging overlay
    overlay = draw_ground_truth(
        warped, warped_gt
    )

    # Locate results directory
    results_dir = (
        Path(__file__).resolve().parent.parent
        / "results"
    )
    results_dir.mkdir(exist_ok=True)

    # Save generated images
    cv2.imwrite(
        str(results_dir / "runway_perspective.png"),
        warped
    )

    cv2.imwrite(
        str(results_dir / "runway_perspective_gt.png"),
        overlay
    )

    # Save ground truth
    with open(
        results_dir / "perspective_ground_truth.json",
        "w"
    ) as file:
        json.dump(warped_gt, file, indent=4)

    # Print homography
    print("Homography matrix:")
    print(H)

    print("\nTransformed ground truth:")
    print(json.dumps(warped_gt, indent=4))

    # Display images
    cv2.imshow("Original runway", image)
    cv2.imshow("Perspective runway", warped)
    cv2.imshow("Ground truth overlay", overlay)

    cv2.waitKey(0)
    cv2.destroyAllWindows()
