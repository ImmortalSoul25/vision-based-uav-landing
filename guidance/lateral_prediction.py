"""Experimental runway-frame lateral feedback for simulated sensor trials."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class LateralPrediction:
    """Three equal closed-loop poles and a final decision corridor."""
    pole_per_s: float = 1.4
    gate_m: float = 20.0
    half_width_m: float = 1.0
    preview_s: float = 1.0
    final_bank_deg: float = 4.0
    bank_margin_deg_per_s: float = 12.0

    def __post_init__(self):
        if not all(math.isfinite(x) and x > 0 for x in vars(self).values()) or self.final_bank_deg >= 90:
            raise ValueError("Expected positive finite feedback parameters")

    def compute(self, cross_m: float, distance_m: float, forward: float, right: float,
                gps_age_s: float, yaw_rate: float, speed: float, tau: float,
                gravity: float, max_bank_deg: float) -> tuple[float, bool]:
        """Return bank command in degrees and a predicted corridor miss.

        Positive cross-track, velocity, bank and yaw rate point right.
        The short extrapolation assumes slowly changing wind during GPS delay.
        """
        if (not all(math.isfinite(x) for x in (cross_m, distance_m, forward, right,
                gps_age_s, yaw_rate, speed, tau, gravity, max_bank_deg))
                or min(speed, tau, gravity, forward) <= 0 or gps_age_s < 0
                or not 0 < max_bank_deg < 90):
            raise ValueError("Invalid prediction input")
        a = speed * yaw_rate
        v = right + gps_age_s * a
        p = self.pole_per_s
        # tau*s^3 + (1+ka)*s^2 + kv*s + ke = tau*(s+p)^3
        u = -(tau*p**3*cross_m + 3*tau*p**2*v + (3*tau*p-1)*a)
        # Gradually reserve roll authority for leveling on short final.
        remaining = max(0., distance_m / forward)
        limit = min(max_bank_deg, self.final_bank_deg
                    + self.bank_margin_deg_per_s * max(0., remaining - tau))
        bank = max(-limit, min(limit, math.degrees(math.atan(u / gravity))))

        # Integrate first-order acceleration using either extreme command.
        # If even the most favorable command misses the gate, flag the approach.
        t = (distance_m - self.gate_m) / forward
        miss = False
        if 0 < t <= self.preview_s:
            lag = tau*t - tau*tau*(1 - math.exp(-t/tau))
            drift = cross_m + v*t + a*lag
            authority = gravity * math.tan(math.radians(max_bank_deg)) * (.5*t*t - lag)
            miss = abs(drift) > self.half_width_m + authority
        return bank, miss
