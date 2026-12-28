"""Simulation-only terminal descent, flare, touchdown and rollout."""

from dataclasses import dataclass, fields
from enum import Enum
import math


from dynamics.aircraft_state import AircraftCommand, AircraftConfig, AircraftState
from dynamics.fixed_wing import FixedWingAircraft, wrap_angle
from dynamics.wind import WindProfile
from simulation.closed_loop_approach import ApproachRun, Termination
from simulation.runway_world import RunwayWorld


class LandingPhase(str, Enum):
    TERMINAL = "TERMINAL"
    FLARE = "FLARE"
    TOUCHDOWN = "TOUCHDOWN"
    ROLLOUT = "ROLLOUT"


class LandingOutcome(str, Enum):
    NO_THRESHOLD_HANDOFF = "NO_THRESHOLD_HANDOFF"
    INVALID_HANDOFF = "INVALID_HANDOFF"
    AIRBORNE_TIMEOUT = "AIRBORNE_TIMEOUT"
    TOUCHDOWN_OUTSIDE_RUNWAY = "TOUCHDOWN_OUTSIDE_RUNWAY"
    TOUCHDOWN_LIMIT_EXCEEDED = "TOUCHDOWN_LIMIT_EXCEEDED"
    RUNWAY_EXIT = "RUNWAY_EXIT"
    STOPPED_ON_RUNWAY = "STOPPED_ON_RUNWAY"


@dataclass(frozen=True)
class LandingConfig:
    """Parameters for the simplified still-air simulation."""

    terminal_speed_mps: float = 15.0
    terminal_gamma_deg: float = -5.0
    flare_height_m: float = 0.8
    flare_speed_mps: float = 12.0
    flare_gamma_deg: float = -2.0
    rollout_deceleration_mps2: float = 2.0
    max_touchdown_sink_mps: float = 1.2
    max_touchdown_heading_deg: float = 5.0
    max_touchdown_bank_deg: float = 5.0
    max_airborne_time_s: float = 20.0
    # Optional kinematic model, with no lateral force or rudder dynamics.
    align_in_flare: bool = False
    max_slip_deg: float = 15.0
    slip_tau_s: float = 0.35
    max_side_speed_mps: float = 0.8


@dataclass(frozen=True)
class LandingSample:
    time_s: float
    phase: LandingPhase
    along_runway_m: float
    cross_track_m: float
    altitude_m: float
    airspeed_mps: float | None
    ground_speed_mps: float
    vertical_speed_mps: float
    yaw_deg: float
    roll_deg: float | None
    gamma_deg: float | None
    command_speed_mps: float | None = None
    command_gamma_deg: float | None = None
    track_deg: float | None = None
    sideslip_deg: float = 0.0
    side_speed_mps: float = 0.0


@dataclass(frozen=True)
class LandingRun:
    samples: list[LandingSample]
    outcome: LandingOutcome
    reason: str
    touchdown: LandingSample | None = None


def _interpolate(start: AircraftState, end: AircraftState, fraction: float) -> AircraftState:
    first, last = start.to_vector(), end.to_vector()
    change = last - first
    change[6] = wrap_angle(change[6])
    state = first + fraction * change
    state[6] = wrap_angle(state[6])
    return AircraftState.from_vector(state)


def _threshold_handoff(approach: ApproachRun) -> tuple[float, AircraftState] | None:
    if approach.termination is not Termination.THRESHOLD_REACHED:
        return None
    final = approach.samples[-1]
    if final.truth.distance_m == 0:
        return final.time_s, final.truth
    if len(approach.samples) < 2:
        return None
    previous = approach.samples[-2]
    if not previous.truth.distance_m > 0 > final.truth.distance_m:
        return None
    fraction = previous.truth.distance_m / (previous.truth.distance_m - final.truth.distance_m)
    state = _interpolate(previous.truth, final.truth, fraction)
    state.distance_m = 0.0
    return previous.time_s + fraction * (final.time_s - previous.time_s), state


def _air_sample(
    time_s: float, phase: LandingPhase, state: AircraftState, command: AircraftCommand | None,
    wind: WindProfile,
    slip_deg: float = 0.0,
) -> LandingSample:
    speed, track = wind.ground_motion(state, time_s)
    # The original dynamics propagate air course. Body yaw = course - sideslip.
    body = (state.yaw_deg - slip_deg + 180) % 360 - 180
    side_speed = speed * math.sin(math.radians(track - body)) if speed else 0.0
    return LandingSample(
        time_s, phase, -state.distance_m, state.cross_track_m, state.altitude_m,
        state.airspeed_mps, speed,
        state.airspeed_mps * math.sin(state.gamma_rad), body,
        state.roll_deg, state.gamma_deg,
        command.airspeed_mps if command is not None else None,
        command.gamma_deg if command is not None else None,
        track, slip_deg, side_speed,
    )


def _inside(x: float, y: float, runway: RunwayWorld) -> bool:
    return 0 <= x <= runway.length and abs(y) <= runway.width / 2


def _boundary_distance(contact: LandingSample, runway: RunwayWorld) -> float:
    """Ray distance along touchdown ground track to the first runway edge."""
    heading = math.radians(contact.track_deg)
    distances = []
    for position, direction, lower, upper in (
        (contact.along_runway_m, math.cos(heading), 0, runway.length),
        (contact.cross_track_m, math.sin(heading), -runway.width / 2, runway.width / 2),
    ):
        if direction != 0:
            boundary = upper if direction > 0 else lower
            distances.append((boundary - position) / direction)
    return min(distances)


def _rollout(
    samples: list[LandingSample], contact: LandingSample, runway: RunwayWorld,
    config: LandingConfig, dt: float,
) -> LandingRun:
    speed = contact.ground_speed_mps
    if speed == 0:
        return LandingRun(samples, LandingOutcome.STOPPED_ON_RUNWAY, "Stationary contact", contact)
    decel = config.rollout_deceleration_mps2
    stop_distance = speed ** 2 / (2 * decel)
    boundary = _boundary_distance(contact, runway)
    exits = boundary < stop_distance
    # Solve s = u*t - a*t²/2 using the smaller root, rationalized to
    # preserve precision at a boundary very close to the touchdown point.
    duration = (
        2 * boundary / (speed + math.sqrt(max(0, speed ** 2 - 2 * decel * boundary)))
        if exits else speed / decel
    )
    heading = math.radians(contact.track_deg)
    times = [tick * dt for tick in range(1, math.ceil(duration / dt))] + [duration]
    for elapsed in times:
        distance = speed * elapsed - 0.5 * decel * elapsed ** 2
        samples.append(LandingSample(
            contact.time_s + elapsed, LandingPhase.ROLLOUT,
            contact.along_runway_m + distance * math.cos(heading),
            contact.cross_track_m + distance * math.sin(heading),
            0.0, None, max(0.0, speed - decel * elapsed), 0.0, contact.yaw_deg, None, None,
            track_deg=contact.track_deg if exits or elapsed < duration else None,
            side_speed_mps=contact.side_speed_mps * max(0, 1 - elapsed / duration) if duration else contact.side_speed_mps,
        ))
    outcome = LandingOutcome.RUNWAY_EXIT if exits else LandingOutcome.STOPPED_ON_RUNWAY
    return LandingRun(samples, outcome, outcome.value, contact)


def run_terminal_landing(
    approach: ApproachRun, *, config: LandingConfig | None = None,
    aircraft_config: AircraftConfig | None = None,
    runway: RunwayWorld | None = None, dt: float = 0.05,
) -> LandingRun:
    """Continue a simulated threshold state with privileged state feedback."""
    config = config if config is not None else LandingConfig()
    runway = runway if runway is not None else RunwayWorld()
    if not all(math.isfinite(getattr(config, field.name)) for field in fields(config)):
        raise ValueError("Landing configuration must be finite")
    if not all(math.isfinite(value) and value > 0 for value in (runway.width, runway.length, dt)):
        raise ValueError("Runway dimensions and integration step must be finite and positive")
    if not -90 < config.terminal_gamma_deg < config.flare_gamma_deg < 0:
        raise ValueError("Flare must command a shallower, negative flight-path angle")
    if not 0 < config.flare_speed_mps <= config.terminal_speed_mps:
        raise ValueError("Flare speed must be positive and no greater than terminal speed")
    if min(
        config.flare_height_m, config.rollout_deceleration_mps2, config.max_airborne_time_s,
        config.max_touchdown_sink_mps, config.max_touchdown_heading_deg,
        config.max_touchdown_bank_deg,
        config.max_slip_deg, config.slip_tau_s, config.max_side_speed_mps,
    ) <= 0:
        raise ValueError("Flare height, deceleration, time and touchdown limits must be positive")

    handoff = _threshold_handoff(approach)
    if handoff is None:
        return LandingRun([], LandingOutcome.NO_THRESHOLD_HANDOFF, approach.reason)
    start_time, state = handoff
    if (
        state.altitude_m <= 0
        or not _inside(0, state.cross_track_m, runway)
        or abs(state.yaw_deg) >= 90
    ):
        return LandingRun([], LandingOutcome.INVALID_HANDOFF, "Threshold state outside terminal envelope")

    aircraft = FixedWingAircraft(state=state, config=aircraft_config, wind=approach.wind)
    aircraft.time = start_time
    phase = LandingPhase.TERMINAL
    slip = 0.0
    samples = []
    max_steps = math.ceil(config.max_airborne_time_s / dt)
    for tick in range(max_steps):
        elapsed = tick * dt
        interval = min(dt, config.max_airborne_time_s - elapsed)
        state = aircraft.state
        if state.altitude_m <= config.flare_height_m:
            phase = LandingPhase.FLARE
        if phase is LandingPhase.FLARE:
            command = AircraftCommand(config.flare_speed_mps, 0.0, config.flare_gamma_deg)
        else:
            command = AircraftCommand(config.terminal_speed_mps, 0.0, config.terminal_gamma_deg)
        command = aircraft.limit_command(command)
        samples.append(_air_sample(start_time + elapsed, phase, state, command, approach.wind, slip))
        after = aircraft.step(command, dt=interval, method="rk4")
        fraction = state.altitude_m / (state.altitude_m - after.altitude_m) if after.altitude_m <= 0 else 1.0
        if config.align_in_flare and phase is LandingPhase.FLARE:
            target = max(-config.max_slip_deg, min(config.max_slip_deg, state.yaw_deg))
            slip += (target - slip) * (1 - math.exp(-fraction * interval / config.slip_tau_s))
        if after.altitude_m > 0:
            continue
        contact_state = _interpolate(state, after, fraction)
        contact_state.altitude_m = 0.0
        contact = _air_sample(
            start_time + elapsed + fraction * interval, LandingPhase.TOUCHDOWN, contact_state, None,
            approach.wind, slip,
        )
        samples.append(contact)
        if not _inside(contact.along_runway_m, contact.cross_track_m, runway):
            return LandingRun(samples, LandingOutcome.TOUCHDOWN_OUTSIDE_RUNWAY, "Contact outside runway", contact)
        exceeded = [
            name for name, value, limit in (
                ("sink rate", -contact.vertical_speed_mps, config.max_touchdown_sink_mps),
                ("heading", abs(contact.yaw_deg), config.max_touchdown_heading_deg),
                ("bank", abs(contact.roll_deg), config.max_touchdown_bank_deg),
            ) if value > limit
        ]
        if config.align_in_flare and abs(contact.side_speed_mps) > config.max_side_speed_mps:
            exceeded.append("side speed")
        if exceeded:
            return LandingRun(
                samples, LandingOutcome.TOUCHDOWN_LIMIT_EXCEEDED, ", ".join(exceeded), contact,
            )
        return _rollout(samples, contact, runway, config, dt)

    samples.append(_air_sample(start_time + config.max_airborne_time_s, phase, aircraft.state, None, approach.wind, slip))
    return LandingRun(samples, LandingOutcome.AIRBORNE_TIMEOUT, "Airborne time limit reached")
