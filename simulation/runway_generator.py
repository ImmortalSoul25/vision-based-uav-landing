import cv2
import numpy as np
from pathlib import Path
import json


def generate_runway(
    image_width=1280,
    image_height=720,
    runway_width=340,
    runway_length=640
):
    """
    Generate a synthetic top-down runway image.

    Returns
    -------
    image : np.ndarray
        BGR runway image of shape (height, width, 3).

    ground_truth : dict
        True runway geometry in pixel coordinates.
    """

    # 1. Validate dimensions
    if not (
        180 <= runway_width < image_width
        and 240 <= runway_length < image_height
    ):
        raise ValueError("Invalid runway dimensions")

    # 2. Define colours in BGR format
    grass_color = (67, 125, 80)
    runway_color = (105, 105, 105)
    marking_color = (255, 255, 255)

    # 3. Create background image
    image = np.zeros(
        (image_height, image_width, 3),
        dtype=np.uint8
    )
    image[:] = grass_color

    # 4. Calculate runway geometry
    cx = image_width // 2
    cy = image_height // 2

    x_left = cx - runway_width // 2
    x_right = x_left + runway_width

    y_top = cy - runway_length // 2
    y_bottom = y_top + runway_length

    # 5. Draw runway surface
    cv2.rectangle(
        image,
        (x_left, y_top),
        (x_right, y_bottom),
        runway_color,
        thickness=-1
    )

    # 6. Draw solid edge markings
    edge_margin = 15
    edge_thickness = 5

    left_edge_x = x_left + edge_margin
    right_edge_x = x_right - edge_margin

    edge_top = y_top + 10
    edge_bottom = y_bottom - 10

    cv2.line(
        image,
        (left_edge_x, edge_top),
        (left_edge_x, edge_bottom),
        marking_color,
        edge_thickness
    )

    cv2.line(
        image,
        (right_edge_x, edge_top),
        (right_edge_x, edge_bottom),
        marking_color,
        edge_thickness
    )

    # 7. Draw dashed centreline
    dash_length = 40
    dash_gap = 30
    centreline_thickness = 5

    centreline_start = y_top + 80
    centreline_end = y_bottom - 80

    for y in range(
        centreline_start,
        centreline_end,
        dash_length + dash_gap
    ):
        dash_end = min(y + dash_length, centreline_end)

        cv2.line(
            image,
            (cx, y),
            (cx, dash_end),
            marking_color,
            centreline_thickness
        )

    # 8. Draw threshold markings
    stripe_width = runway_width // 20
    stripe_length = 45
    stripe_gap = stripe_width

    threshold_margin = 20
    centre_gap = stripe_width

    for i in range(3):

        offset = centre_gap + i * (
            stripe_width + stripe_gap
        )

        left_x = cx - offset - stripe_width
        right_x = cx + offset

        # Draw stripes at both runway ends
        for y in (
            y_top + threshold_margin,
            y_bottom - threshold_margin - stripe_length
        ):

            # Left stripe
            cv2.rectangle(
                image,
                (left_x, y),
                (left_x + stripe_width, y + stripe_length),
                marking_color,
                thickness=-1
            )

            # Right stripe
            cv2.rectangle(
                image,
                (right_x, y),
                (right_x + stripe_width, y + stripe_length),
                marking_color,
                thickness=-1
            )

    # 9. Store ground-truth geometry separately
    ground_truth = {
        "image_size": {
            "width": image_width,
            "height": image_height
        },

        "runway_dimensions": {
            "width_px": runway_width,
            "length_px": runway_length
        },

        "corners": {
            "top_left": [x_left, y_top],
            "top_right": [x_right, y_top],
            "bottom_right": [x_right, y_bottom],
            "bottom_left": [x_left, y_bottom]
        },

        "left_edge": [
            [left_edge_x, edge_top],
            [left_edge_x, edge_bottom]
        ],

        "right_edge": [
            [right_edge_x, edge_top],
            [right_edge_x, edge_bottom]
        ],

        "centreline": [
            [cx, centreline_start],
            [cx, centreline_end]
        ],

        "runway_center": [
            (x_left + x_right) / 2,
            (y_top + y_bottom) / 2
        ]
    }

    return image, ground_truth


if __name__ == "__main__":

    # Generate runway
    image, ground_truth = generate_runway()

    # Locate project results directory
    results_dir = (
        Path(__file__).resolve().parent.parent / "results"
    )
    results_dir.mkdir(exist_ok=True)

    # Save runway image
    image_path = results_dir / "runway_topdown.png"

    if not cv2.imwrite(str(image_path), image):
        raise IOError("Failed to save runway image")

    # Save ground-truth coordinates
    with open(
        results_dir / "runway_ground_truth.json",
        "w"
    ) as file:
        json.dump(ground_truth, file, indent=4)

    # Print information
    print("Runway generated successfully!")
    print("Image shape:", image.shape)
    print(json.dumps(ground_truth, indent=4))

    # Display image
    cv2.imshow("Synthetic Runway", image)

    cv2.waitKey(0)
    cv2.destroyAllWindows()
