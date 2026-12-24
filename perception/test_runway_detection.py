import argparse
import cv2
from pathlib import Path

from perception.runway_detection import (
    detect_runway,
    draw_runway
)

from perception.line_detection import draw_segments


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        default="results/runway_perspective.png"
    )

    args = parser.parse_args()

    image = cv2.imread(args.image)

    if image is None:
        raise FileNotFoundError(args.image)

    runway, debug = detect_runway(image)

    raw_overlay = draw_segments(
        image,
        debug["raw_lines"],
        color=(0, 0, 255)
    )

    filtered_overlay = draw_segments(
        image,
        debug["filtered_lines"],
        color=(0, 255, 0)
    )

    final_overlay = draw_runway(image, runway)

    print("Raw lines:", len(debug["raw_lines"]))
    print("Filtered lines:", len(debug["filtered_lines"]))

    if runway is None:

        print("No valid runway pair found")

    else:

        print("Candidate runway detected")

        print(
            "Left boundary:",
            runway["left"]["a"],
            runway["left"]["b"]
        )

        print(
            "Right boundary:",
            runway["right"]["a"],
            runway["right"]["b"]
        )

        print("Near width:", runway["near_width"])
        print("Far width:", runway["far_width"])
        print("Pair score:", runway["score"])

    outputs = {
        "original": image,
        "edges": debug["edges"],
        "roi_edges": debug["roi_edges"],
        "raw_lines": raw_overlay,
        "filtered_lines": filtered_overlay,
        "detected_runway": final_overlay
    }

    output_dir = (
        Path("results/runway_detection")
        / Path(args.image).stem
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    for name, output in outputs.items():

        cv2.imwrite(
            str(output_dir / f"{name}.png"),
            output
        )

        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
        cv2.imshow(name, output)
        cv2.resizeWindow(name, 960, 540)

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
