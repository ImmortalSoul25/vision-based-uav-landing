import argparse
import cv2

from perception.edge_detection import detect_edges

from perception.line_detection import (
    detect_line_segments,
    draw_segments
)

from perception.line_filtering import (
    apply_roi,
    filter_segments
)

from perception.runway_detection import (
    select_runway_pair,
    draw_runway
)


def nothing(value):
    pass


def tune_lines(image):

    window = "Hough Parameter Tuning"

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 1000, 650)

    cv2.createTrackbar(
        "Votes", window, 40, 200, nothing
    )

    cv2.createTrackbar(
        "Min Length", window, 40, 400, nothing
    )

    cv2.createTrackbar(
        "Max Gap", window, 20, 150, nothing
    )

    cv2.createTrackbar(
        "Min Angle", window, 20, 85, nothing
    )

    cv2.createTrackbar(
        "ROI Top %", window, 20, 80, nothing
    )

    edges, _ = detect_edges(image)

    previous = None

    while True:
        
        try:
            if cv2.getWindowProperty(
            window, cv2.WND_PROP_VISIBLE
        ) < 1:
             break
        
        except cv2.error:
            break

        votes = max(1, cv2.getTrackbarPos(
        "Votes", window
        ))

        min_length = max(1, cv2.getTrackbarPos(
            "Min Length", window
        ))

        max_gap = cv2.getTrackbarPos(
            "Max Gap", window
        )

        min_angle = cv2.getTrackbarPos(
            "Min Angle", window
        )

        roi = cv2.getTrackbarPos(
            "ROI Top %", window
        ) / 100

        parameters = (
            votes,
            min_length,
            max_gap,
            min_angle,
            roi
        )

        if parameters != previous:

            roi_edges = apply_roi(edges, roi)

            lines = detect_line_segments(
                roi_edges,
                threshold=votes,
                min_line_length=min_length,
                max_line_gap=max_gap
            )

            filtered = filter_segments(
                lines,
                image.shape,
                min_angle=min_angle,
                min_length_fraction=0
            )

            runway = select_runway_pair(
                filtered,
                image.shape
            )

            overlay = draw_segments(
                image,
                filtered,
                color=(0, 180, 0),
                thickness=1
            )

            overlay = draw_runway(
                overlay,
                runway
            )

            cv2.imshow(window, overlay)

            print(
                f"Raw={len(lines)}, "
                f"Filtered={len(filtered)}, "
                f"Pair found={runway is not None}"
            )

            previous = parameters

        key = cv2.waitKey(30) & 0xFF

        if key == ord("q") or key == 27:
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        default="results/runway_perspective.png"
    )

    args = parser.parse_args()

    image = cv2.imread(args.image)

    if image is None:
        raise FileNotFoundError(args.image)

    tune_lines(image)
