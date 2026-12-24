import csv
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path


def main():

    root = Path(__file__).resolve().parent.parent

    csv_path = (
        root / "results" / "geometry_evaluation.csv"
    )

    with open(csv_path) as file:
        records = list(csv.DictReader(file))

    scenarios = sorted({
        row["scenario"]
        for row in records
    })

    x = np.arange(len(scenarios))

    for metric, title in [
        ("left_mae", "Left Boundary MAE"),
        ("right_mae", "Right Boundary MAE"),
        ("center_error", "Centreline Error"),
        ("vp_error", "Vanishing Point Error")
    ]:

        baseline = []
        refined = []

        for scenario in scenarios:

            for detector, values in [
                ("baseline", baseline),
                ("refined", refined)
            ]:

                matches = [
                    row for row in records
                    if row["scenario"] == scenario
                    and row["detector"] == detector
                ]

                value = (
                    float(matches[0][metric])
                    if matches else np.nan
                )

                values.append(value)

        plt.figure(figsize=(11, 5))

        plt.bar(
            x - 0.2,
            baseline,
            width=0.4,
            label="Baseline"
        )

        plt.bar(
            x + 0.2,
            refined,
            width=0.4,
            label="Refined"
        )

        plt.xticks(
            x, scenarios,
            rotation=30,
            ha="right"
        )

        plt.ylabel("Error (pixels)")
        plt.title(title)
        plt.legend()
        plt.grid(axis="y", alpha=0.3)

        plt.tight_layout()

        plt.savefig(
            root / "results" / f"{metric}.png",
            dpi=150
        )

    plt.show()


if __name__ == "__main__":
    main()
