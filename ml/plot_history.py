"""Plot M.9 learning curves in the main environment (matplotlib)."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(folder: Path, dest: Path):
    with (folder/"history.csv").open(newline="") as stream:
        data = list(csv.DictReader(stream))
    def series(key):
        return np.array([float(r[key]) if r[key] else np.nan for r in data])

    epochs = series("epoch")
    best = epochs[np.nanargmax(series("eval_iou"))]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.8), dpi=150)
    fig.subplots_adjust(top=.84, bottom=.1, hspace=.4, wspace=.18)
    fig.suptitle("M.9    Synthetic approach segmentation", x=.122, y=.966,
                 ha="left", fontsize=17, weight="bold", color="#162e47")
    fig.text(.124, .895, f"Vertical line marks epoch {best:.0f}, selected by validation target IoU.   "
             "One predicted target pixel counts as a negative-frame error.", fontsize=10)
    for ax, title, first, second, labels in [
            (axes[0, 0], "Combined loss", "train_loss", "eval_loss", ("Training", "Validation")),
            (axes[0, 1], "Target IoU", "train_iou", "eval_iou", ("Training", "Validation")),
            (axes[1, 0], "Validation target pixels", "eval_precision", "eval_recall", ("Precision", "Recall")),
            (axes[1, 1], "False-positive frame rate", "train_negative_frame_rate",
             "eval_negative_frame_rate", ("Training", "Validation"))]:
        ax.plot(epochs, series(first), color="#285591", lw=1.8, label=labels[0])
        ax.plot(epochs, series(second), color="#c9512d", lw=1.8, marker=".", label=labels[1])
        ax.axvline(best, color="#67858b", ls="--", lw=1)
        ax.set_title(title, loc="left", weight="bold", size=11)
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=.18)
        ax.legend(frameon=False, fontsize=8, loc="best")
        ax.set_ylim(bottom=0, top=None if first.endswith("loss") else 1.04)
    for ax in axes[1]:
        ax.set_xlabel("Epoch")
    fig.savefig(dest, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    plot(args.folder, args.dest)
