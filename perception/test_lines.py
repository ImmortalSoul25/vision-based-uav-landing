print("Script started", flush=True)

import argparse
import cv2
from pathlib import Path

from perception.line_detection import (
    extract_lines,
    draw_segments,
    line_properties
)


def main():
    print("Main function started", flush=True)

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        default="results/runway_perspective.png"
    )

    args = parser.parse_args()

    print("Loading image:", args.image, flush=True)

    image = cv2.imread(args.image)

    if image is None:
        raise FileNotFoundError(args.image)

    print("Image loaded:", image.shape, flush=True)

    print("Extracting lines...", flush=True)

    lines, debug = extract_lines(image)

    print("Line extraction complete", flush=True)
    print("Detected segments:", len(lines))

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        default="results/runway_perspective.png"
    )

    args = parser.parse_args()

    image = cv2.imread(args.image)

    if image is None:
        raise FileNotFoundError(args.image)

    lines, debug = extract_lines(image)

    print("Detected segments:", len(lines))

    for i, line in enumerate(lines):

        properties = line_properties(line)

        print(
            f"Line {i + 1}: "
            f"Length={properties['length']:.1f}px, "
            f"Angle={properties['angle']:.1f} deg"
        )

    overlay = draw_segments(image, lines)

    output_dir = Path("results/lines")
    output_dir.mkdir(parents=True, exist_ok=True)

    name = Path(args.image).stem

    cv2.imwrite(
        str(output_dir / f"{name}_lines.png"),
        overlay
    )

    for title, output in [
        ("Original", image),
        ("Canny Edges", debug["edges"]),
        ("Hough Lines", overlay)
    ]:
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        cv2.imshow(title, output)
        cv2.resizeWindow(title, 960, 540)

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
