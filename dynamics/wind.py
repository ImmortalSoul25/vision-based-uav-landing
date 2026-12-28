"""Horizontal runway-frame wind in m/s, positive forward and right."""

from dataclasses import astuple, dataclass
import math

from dynamics.aircraft_state import AircraftState


@dataclass(frozen=True)
class WindProfile:
    """Uniform steady wind plus one raised-cosine gust with specified peak."""

    along_mps: float = 0.0
    right_mps: float = 0.0
    gust_along_mps: float = 0.0
    gust_right_mps: float = 0.0
    start_s: float = 0.0
    duration_s: float = 1.0
    # (absolute seconds, forward m/s, right m/s), additive to steady wind and gust
    knots: tuple[tuple[float, float, float], ...] = ()

    def __post_init__(self):
        if not all(map(math.isfinite, astuple(self)[:-1])) or self.duration_s <= 0 or self.start_s < 0:
            raise ValueError("Expected finite wind, nonnegative start and positive duration")
        previous = -1.0
        for t, x, y in self.knots:
            if not all(map(math.isfinite, (t, x, y))) or t < 0 or t <= previous:
                raise ValueError("Wind samples require finite values and increasing nonnegative times")
            previous = t

    def at(self, time_s: float) -> tuple[float, float]:
        if not math.isfinite(time_s):
            raise ValueError("Invalid wind time")
        phase = (time_s - self.start_s) / self.duration_s
        weight = math.sin(math.pi * phase) ** 2 if 0 < phase < 1 else 0.0
        x = self.along_mps + weight * self.gust_along_mps
        y = self.right_mps + weight * self.gust_right_mps
        if not self.knots:
            return x, y
        t0, x0, y0 = self.knots[0]
        for t1, x1, y1 in self.knots[1:]:
            if time_s <= t1:
                fraction = max(0.0, (time_s - t0) / (t1 - t0))
                return x + x0 + fraction * (x1 - x0), y + y0 + fraction * (y1 - y0)
            t0, x0, y0 = t1, x1, y1
        return x + x0, y + y0

    def ground_motion(self, state: AircraftState, time_s: float) -> tuple[float, float]:
        """Return horizontal speed and track in degrees. Track is undefined at rest."""
        wx, wy = self.at(time_s)
        horizontal = state.airspeed_mps * math.cos(state.gamma_rad)
        vx = horizontal * math.cos(state.yaw_rad) + wx
        vy = horizontal * math.sin(state.yaw_rad) + wy
        speed = math.hypot(vx, vy)
        return speed, math.degrees(math.atan2(vy, vx)) if speed else math.nan
