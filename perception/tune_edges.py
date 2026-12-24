import cv2
from pathlib import Path

from perception.edge_detection import detect_edges


def nothing(value):
    pass


def tune_edges(image):

    window = "Canny Parameter Tuning"

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 1000, 650)

    # Threshold trackbars
    cv2.createTrackbar(
        "Low", window, 50, 500, nothing
    )

    cv2.createTrackbar(
        "High", window, 150, 1000, nothing
    )

    # Kernel index: 0 -> 1, 1 -> 3, 2 -> 5 ...
    cv2.createTrackbar(
        "Blur", window, 2, 7, nothing
    )

    previous = None

    while True:

        low = cv2.getTrackbarPos(
            "Low", window
        )

        high = cv2.getTrackbarPos(
            "High", window
        )

        blur_index = cv2.getTrackbarPos(
            "Blur", window
        )

        kernel_size = 2 * blur_index + 1

        # Ensure thresholds remain valid
        high = max(high, low + 1)

        parameters = (
            low, high, kernel_size
        )

        # Recalculate only when parameters change
        if parameters != previous:

            edges, _ = detect_edges(
                image,
                low_threshold=low,
                high_threshold=high,
                kernel_size=kernel_size
            )

            cv2.imshow(window, edges)

            print(
                f"Low={low}, "
                f"High={high}, "
                f"Kernel={kernel_size}"
            )

            previous = parameters

        key = cv2.waitKey(30) & 0xFF

        # Press Q or Escape to exit
        if key == ord("q") or key == 27:
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":

    results_dir = (
        Path(__file__).resolve().parent.parent
        / "results"
    )

    image = cv2.imread(
        str(results_dir / "runway_perspective.png")
    )

    if image is None:
        raise FileNotFoundError(
            "Run Module 2 first"
        )

    tune_edges(image)
