import argparse
import cv2
import numpy as np

from pathlib import Path

from perception.refined_detector import (
    detect_runway_refined
)

from perception.geometry_visualization import (
    draw_geometry
)

from perception.line_detection import (
    draw_segments
)

from perception.runway_detection import (
    draw_runway
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        default="results/runway_perspective.png"
    )

    parser.add_argument(
        "--no-gui",
        action="store_true"
    )

    args = parser.parse_args()

    print("Loading:", args.image, flush=True)

    image = cv2.imread(args.image)

    if image is None:
        raise FileNotFoundError(args.image)

    result, debug = detect_runway_refined(image)

    final_overlay = draw_geometry(
        image, result
    )

    outputs = {
        "geometry": final_overlay
    }

    if "baseline" in debug:

        outputs["baseline"] = draw_runway(
            image, debug["baseline"]
        )

    if "left_cluster" in debug:

        cluster_overlay = draw_segments(
            image,
            debug["left_cluster"],
            color=(255, 150, 0)
        )

        cluster_overlay = draw_segments(
            cluster_overlay,
            debug["right_cluster"],
            color=(0, 255, 255)
        )

        outputs["clusters"] = cluster_overlay

    if result is None:

        print("No valid refined geometry found")

    else:

        print("\nREFINED BOUNDARIES")

        for side in ["left", "right"]:

            line = result[side]

            print(f"\n{side.upper()}")

            print(
                f"x = {line['a']:.6f}*y "
                f"+ ({line['b']:.6f})"
            )

            print(
                f"Inliers: "
                f"{line['inlier_count']}/"
                f"{line['point_count']}"
            )

            print(
                f"Inlier ratio: "
                f"{line['inlier_ratio']:.2%}"
            )

            print(
                f"RMSE: {line['rmse']:.3f} px"
            )

        print("\nRUNWAY GEOMETRY")

        for key, value in result["alignment"].items():

            if isinstance(value, float):
                print(f"{key}: {value:.4f}")

            else:
                print(f"{key}: {value}")

    output_dir = (
        Path("results/geometry")
        / Path(args.image).stem
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    for name, output in outputs.items():

        path = output_dir / f"{name}.png"

        if not cv2.imwrite(str(path), output):
            raise IOError(f"Could not save {path}")

        print("Saved:", path)

        if not args.no_gui:

            cv2.namedWindow(
                name, cv2.WINDOW_NORMAL
            )

            cv2.imshow(name, output)

    if not args.no_gui:

        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
