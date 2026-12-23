import cv2
import numpy as np
import json
from pathlib import Path

from simulation.runway_generator import generate_runway
from simulation.perspective_transform import (
    apply_perspective
)


SCENARIOS = {
    "centered": [
        [590, 220],
        [690, 220],
        [1080, 680],
        [200, 680]
    ],

    "runway_left": [
        [390, 220],
        [490, 220],
        [880, 680],
        [0, 680]
    ],

    "runway_right": [
        [790, 220],
        [890, 220],
        [1280, 680],
        [400, 680]
    ],

    "skewed_left": [
        [390, 220],
        [490, 220],
        [1080, 680],
        [200, 680]
    ],

    "skewed_right": [
        [790, 220],
        [890, 220],
        [1080, 680],
        [200, 680]
    ],

    "distant": [
        [610, 280],
        [670, 280],
        [840, 520],
        [440, 520]
    ],

    "partial_visibility": [
        [590, 150],
        [690, 150],
        [1450, 850],
        [-170, 850]
    ]
}


def generate_scenarios():

    image, ground_truth = generate_runway()

    output_dir = (
        Path(__file__).resolve().parent.parent
        / "results"
        / "scenarios"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    for name, points in SCENARIOS.items():

        warped, warped_gt, _ = apply_perspective(
            image,
            ground_truth,
            np.float32(points)
        )

        cv2.imwrite(
            str(output_dir / f"{name}.png"),
            warped
        )

        with open(
            output_dir / f"{name}_gt.json",
            "w"
        ) as file:
            json.dump(warped_gt, file, indent=4)

        print(f"Generated: {name}")


if __name__ == "__main__":
    generate_scenarios()
