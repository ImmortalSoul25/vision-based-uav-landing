import cv2
import numpy as np
import time
from pathlib import Path

from perception.edge_detection import detect_edges


def evaluate_scenarios():

    results_dir = (
        Path(__file__).resolve().parent.parent
        / "results"
    )

    input_dir = results_dir / "scenarios"
    output_dir = results_dir / "scenario_edges"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    image_paths = sorted(
        input_dir.glob("*.png")
    )

    if not image_paths:
        raise FileNotFoundError(
            "No scenario images found"
        )

    print(
        f"{'Scenario':<25}"
        f"{'Edges':>10}"
        f"{'Density':>12}"
        f"{'Time (ms)':>12}"
    )

    print("-" * 59)

    for image_path in image_paths:

        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Skipped: {image_path.name}")
            continue

        # Measure processing time
        start = time.perf_counter()

        edges, _ = detect_edges(image)

        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000

        edge_count = np.count_nonzero(edges)
        density = edge_count / edges.size

        cv2.imwrite(
            str(output_dir / image_path.name),
            edges
        )

        print(
            f"{image_path.stem:<25}"
            f"{edge_count:>10}"
            f"{density:>11.2%}"
            f"{elapsed_ms:>12.2f}"
        )


if __name__ == "__main__":
    evaluate_scenarios()
