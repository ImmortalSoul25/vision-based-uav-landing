import cv2
import numpy as np

from perception.runway_geometry import x_at_y


def draw_model_line(
    image,
    line,
    y_start,
    y_end,
    color,
    thickness=2
):
    """Draw a mathematical line inside the image."""

    height, width = image.shape[:2]

    p1 = (
        int(round(x_at_y(line, y_start))),
        int(round(y_start))
    )

    p2 = (
        int(round(x_at_y(line, y_end))),
        int(round(y_end))
    )

    visible, p1, p2 = cv2.clipLine(
        (0, 0, width, height),
        p1,
        p2
    )

    if visible:
        cv2.line(
            image, p1, p2,
            color, thickness,
            cv2.LINE_AA
        )


def draw_geometry(image, result):

    overlay = image.copy()

    height, width = image.shape[:2]

    font_scale = max(0.4, height / 1000)

    if result is None:

        cv2.putText(
            overlay,
            "No valid runway geometry",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 0, 255),
            2
        )

        return overlay

    left = result["left"]
    right = result["right"]

    geometry = result["alignment"]

    # Draw observed portions of fitted boundaries
    for line, color in [
        (left, (255, 150, 0)),
        (right, (0, 255, 255))
    ]:

        draw_model_line(
            overlay,
            line,
            line["y_min"],
            line["y_max"],
            color,
            thickness=3
        )

    # Draw estimated centreline
    y_start = min(
        left["y_min"],
        right["y_min"]
    )

    y_end = max(
        left["y_max"],
        right["y_max"]
    )

    draw_model_line(
        overlay,
        geometry["centerline"],
        y_start,
        y_end,
        (255, 255, 255),
        thickness=2
    )

    # Draw camera reference
    cx = int(round(
        geometry["image_center"][0]
    ))

    cv2.line(
        overlay,
        (cx, 0),
        (cx, height - 1),
        (255, 255, 0),
        1
    )

    # Draw vanishing point if visible
    vp = geometry["vanishing_point"]

    if vp is not None:

        vx, vy = vp

        if 0 <= vx < width and 0 <= vy < height:

            point = (
                int(round(vx)),
                int(round(vy))
            )

            cv2.circle(
                overlay,
                point,
                5,
                (0, 0, 255),
                -1
            )

            cv2.putText(
                overlay,
                "VP",
                (point[0] + 7, point[1] - 7),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (0, 0, 255),
                1
            )

    # Reference-row width
    y = int(round(geometry["reference_y"]))

    xl = int(round(geometry["left_x"]))
    xr = int(round(geometry["right_x"]))
    xc = int(round(geometry["center_x"]))

    cv2.line(
        overlay,
        (xl, y),
        (xr, y),
        (0, 255, 0),
        2
    )

    # Lateral alignment error
    cv2.line(
        overlay,
        (cx, y),
        (xc, y),
        (0, 0, 255),
        3
    )

    cv2.circle(
        overlay,
        (xc, y),
        4,
        (255, 255, 255),
        -1
    )

    # Display numerical measurements
    labels = [
        f"Lateral: {geometry['lateral_error_px']:+.1f} px",
        f"Angle: {geometry['angular_error_deg']:+.2f} deg",
        f"Norm. error: {geometry['normalized_error']:+.3f}",
        f"Width: {geometry['runway_width_px']:.1f} px"
    ]

    for i, label in enumerate(labels):

        cv2.putText(
            overlay,
            label,
            (10, 25 + i * 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 255, 0),
            1,
            cv2.LINE_AA
        )

    return overlay
