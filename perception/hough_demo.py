import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def hough_accumulator(edges):

    height, width = edges.shape

    # Maximum possible rho
    diagonal = int(np.ceil(
        np.hypot(width, height)
    ))

    # Parameter space
    theta_degrees = np.arange(0, 180)
    thetas = np.deg2rad(theta_degrees)

    rhos = np.arange(
        -diagonal, diagonal + 1
    )

    accumulator = np.zeros(
        (len(rhos), len(thetas)),
        dtype=np.int32
    )

    # Precompute trigonometric values
    cos_theta = np.cos(thetas)
    sin_theta = np.sin(thetas)

    theta_indices = np.arange(len(thetas))

    # Extract coordinates of all edge pixels
    ys, xs = np.where(edges > 0)

    # Each edge pixel votes for possible lines
    for x, y in zip(xs, ys):

        rho_values = (
            x * cos_theta + y * sin_theta
        )

        rho_indices = (
            np.rint(rho_values).astype(int)
            + diagonal
        )

        accumulator[
            rho_indices,
            theta_indices
        ] += 1

    return accumulator, rhos, theta_degrees


if __name__ == "__main__":

    root = Path(__file__).resolve().parent.parent

    edges = cv2.imread(
        str(root / "results" / "runway_edges.png"),
        cv2.IMREAD_GRAYSCALE
    )

    if edges is None:
        raise FileNotFoundError(
            "Run Module 3 first"
        )

    accumulator, rhos, thetas = (
        hough_accumulator(edges)
    )

    # Locate strongest accumulator peak
    rho_idx, theta_idx = np.unravel_index(
        np.argmax(accumulator),
        accumulator.shape
    )

    print("Strongest detected line:")
    print("Rho:", rhos[rho_idx])
    print("Theta:", thetas[theta_idx])
    print("Votes:", accumulator[rho_idx, theta_idx])

    plt.figure(figsize=(10, 7))

    plt.imshow(
        np.log1p(accumulator),
        extent=[
            thetas[0] - 0.5,
            thetas[-1] + 0.5,
            rhos[0] - 0.5,
            rhos[-1] + 0.5
        ],
        origin="lower",
        aspect="auto",
        cmap="hot"
    )

    plt.xlabel("Theta (degrees)")
    plt.ylabel("Rho (pixels)")
    plt.title("Hough Transform Accumulator")
    plt.colorbar(label="Log(1 + votes)")

    plt.tight_layout()
    plt.savefig(
        root / "results" / "hough_accumulator.png",
        dpi=150
    )

    plt.show()
