"""Experimental final-approach checks using measured motion only."""

import math

from dynamics.aircraft_state import AircraftCommand, AircraftConfig
from estimation.state_estimator import NavigationState
from guidance.wind_guidance import VelocityMeasurement


def project_attitude(yaw: float, rate: float, speed: float, bank_command_deg: float,
                     seconds: float, config: AircraftConfig) -> tuple[float, float]:
    """Predict bank and heading in degrees for a held command and airspeed.

    Invert coordinated-turn rate (rad/s), solve the first-order bank response,
    then integrate heading with Simpson quadrature over the short horizon.
    """
    if not all(map(math.isfinite, (yaw, rate, speed, bank_command_deg, seconds,
                                   config.gravity, config.tau_roll))) or (
            min(speed, config.gravity, config.tau_roll) <= 0 or seconds < 0):
        raise ValueError("Invalid attitude projection inputs")
    bank = math.atan(rate * speed / config.gravity)
    target = math.radians(bank_command_deg)

    def roll(t: float) -> float:
        return target + (bank - target) * math.exp(-t / config.tau_roll)

    end = roll(seconds)
    turn = config.gravity / speed * seconds / 6 * (
        math.tan(bank) + 4 * math.tan(roll(seconds / 2)) + math.tan(end))
    return math.degrees(end), math.degrees(yaw + turn)


def check_arrival(nav: NavigationState, velocity: VelocityMeasurement, rate: float,
                  command: AircraftCommand, config: AircraftConfig) -> str | None:
    """Apply legacy attitude limits within one roll time constant of arrival."""
    if velocity.forward <= 0:
        return "No forward progress"
    seconds = max(0.0, nav.distance / velocity.forward)
    if seconds > config.tau_roll:
        return None
    bank, heading = project_attitude(nav.yaw, rate, velocity.airspeed,
                                     command.roll_deg, seconds, config)
    if abs(bank) > 5:
        return "Projected bank outside limit"
    if abs(heading) > 5:
        return "Projected heading outside limit"
    return None
