"""Measured-velocity navigation for the horizontal, zero-sideslip model."""

from dataclasses import dataclass
import math

from dynamics.aircraft_state import AircraftCommand
from guidance.controller import ApproachController, GuidanceMeasurement, wrap_angle_deg


@dataclass(frozen=True)
class VelocityMeasurement:
    forward: float
    right: float
    airspeed: float
    gamma_rad: float

    def __post_init__(self):
        if not all(map(math.isfinite, vars(self).values())) or self.airspeed <= 0:
            raise ValueError("Invalid velocity sample")
        if abs(self.gamma_rad) >= math.pi / 2:
            raise ValueError("Expected forward flight")

    @classmethod
    def from_north_east(cls, north: float, east: float, runway_rad: float,
                        airspeed: float, gamma_rad: float):
        """Rotate horizontal m/s into axes aligned with runway bearing clockwise from north."""
        c, s = math.cos(runway_rad), math.sin(runway_rad)
        return cls(north * c + east * s, east * c - north * s, airspeed, gamma_rad)

    def estimate_wind(self, yaw_rad: float) -> tuple[float, float]:
        horizontal = self.airspeed * math.cos(self.gamma_rad)
        return (self.forward - horizontal * math.cos(yaw_rad),
                self.right - horizontal * math.sin(yaw_rad))


class InfeasiblePath(ValueError):
    """The measured velocity cannot support the requested path."""


def wind_command(controller: ApproachController, pose: GuidanceMeasurement,
                 velocity: VelocityMeasurement) -> AircraftCommand:
    """Solve the horizontal wind triangle and apply vertical ground-speed feedback."""
    config = controller.config
    _, lateral = controller.lateral_guidance(pose)
    _, vertical = controller.vertical_guidance(pose)
    track = math.radians(lateral["desired_heading_deg"])
    wx, wy = velocity.estimate_wind(math.radians(pose.yaw_deg))
    across = wy * math.cos(track) - wx * math.sin(track)
    along = wx * math.cos(track) + wy * math.sin(track)
    horizontal = velocity.airspeed * math.cos(velocity.gamma_rad)
    if abs(across) >= horizontal or velocity.forward <= 0:
        raise InfeasiblePath("No forward progress or insufficient crosswind authority")
    crab = math.asin(-across / horizontal)
    if horizontal * math.cos(crab) + along <= 0:
        raise InfeasiblePath("No progress on requested track")
    error = wrap_angle_deg(math.degrees(track + crab) - pose.yaw_deg)
    bank = max(-config.max_bank_deg, min(config.max_bank_deg, config.heading_gain * error))
    sink = velocity.forward * math.tan(math.radians(config.glide_angle_deg))
    if sink > velocity.airspeed:
        raise InfeasiblePath("Required sink exceeds airspeed")
    feedforward = -math.degrees(math.asin(sink / velocity.airspeed))
    if feedforward < config.min_gamma_deg:
        raise InfeasiblePath("Glide slope exceeds descent limit")
    # Scale the time-domain correction to maintain convergence per metre.
    speed_ratio = velocity.forward / config.approach_speed_mps
    gamma = feedforward - config.altitude_gain * speed_ratio * vertical["altitude_error_m"]
    return AircraftCommand(config.approach_speed_mps, bank,
                           max(config.min_gamma_deg, min(config.max_gamma_deg, gamma)))
