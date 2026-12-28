"""Empirical range calibration for the synthetic 90-degree 1280x720 renderer."""

import math

import numpy as np


# Fixed before closed-loop validation. Reproduce with simulation.calibrate_range.
BIAS_PER_M = 0.0001423086535497537


def correct_distance(z: float) -> float:
    """Subtract fitted bias within the measured range, in metres."""
    if not math.isfinite(z) or z <= 0:
        raise ValueError("Expected a positive finite visual distance")
    return z - BIAS_PER_M * z ** 2 if 10 <= z <= 160 else z


def distance_std(distance: float) -> float:
    """Approximate single-pose scatter at the training bin centres in metres."""
    return float(np.interp(distance, [25, 75, 130], [0.075, 0.348, 0.703]))
