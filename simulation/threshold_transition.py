"""Bounded handoff between discrete navigation and the simulator crossing event."""

import math


def crossing_offset(previous_m: float, current_m: float, forward_mps: float,
                    dt: float, sigma_m: float | None = None) -> float | None:
    """Return estimated crossing time relative to now, or None for an invalid crossing.

    Only a continuous prediction across zero in one nominal tick is eligible.
    The previous measured forward velocity drives that prediction. The caller
    separately checks sensor freshness, command feasibility and approach stability.
    """
    if not all(map(math.isfinite, (previous_m, current_m, forward_mps, dt))):
        return None
    if not (previous_m > 0 >= current_m and forward_mps > 0 and 0 < dt <= 0.05):
        return None
    travel = forward_mps * dt
    if not math.isclose(previous_m - current_m, travel, abs_tol=1e-8):
        return None
    if sigma_m is not None and not (math.isfinite(sigma_m) and 0 < sigma_m <= travel):
        return None
    return current_m / forward_mps
