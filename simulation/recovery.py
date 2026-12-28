"""Simulation-only stability monitoring and bounded GPS circuit experiments."""

from dataclasses import dataclass, field
import math
from typing import Callable

from dynamics.aircraft_state import AircraftCommand, AircraftState
from dynamics.fixed_wing import FixedWingAircraft, wrap_angle
from dynamics.wind import WindProfile
from estimation.state_estimator import NavigationState
from estimation.kalman_estimator import KalmanConfig
from guidance.wind_guidance import VelocityMeasurement
from simulation.closed_loop_approach import ApproachRun, Termination, run_approach, scenario_state
from simulation.evaluate_visibility import camera_renderer
from simulation.sensors import SensorSuite
from simulation.terminal_landing import LandingConfig, LandingRun, run_terminal_landing


@dataclass(frozen=True)
class RecoveryConfig:
    """Experimental geometry in metres and limits for the synthetic scene."""
    height_m: float = 15
    circuit_size_m: float = 220
    entry_m: float = 150
    max_age_s: float = 0.9
    decision_distance_m: float = 20
    max_track_deg: float = 6
    max_cross_m: float = 1
    max_retries: int = 1
    timeout_s: float = 150

    def __post_init__(self):
        if type(self.max_retries) is not int or self.max_retries < 0:
            raise ValueError("Retries must be a nonnegative integer")
        if any(not math.isfinite(v) or v <= 0 for k, v in vars(self).items() if k != "max_retries"):
            raise ValueError("Recovery dimensions and limits must be positive and finite")

    def monitor(self, nav: NavigationState, velocity: VelocityMeasurement, age: float | None) -> str | None:
        """Use navigation inputs only. Recheck on every approach tick."""
        if age is not None and age > self.max_age_s + 1e-12:
            return "Stale visual correction"
        if nav.distance <= self.decision_distance_m:
            track = math.degrees(math.atan2(velocity.right, velocity.forward))
            if abs(track) > self.max_track_deg or abs(nav.cross_track) > self.max_cross_m:
                return "Unstable final track"
            if abs(nav.altitude - 2 - nav.distance * math.tan(math.radians(5))) > 0.9:
                return "Unstable final height"
        return None


@dataclass
class Mission:
    attempts: list[ApproachRun] = field(default_factory=list)
    recovery: list[dict] = field(default_factory=list)
    terminal: LandingRun | None = None
    outcome: str = ""


@dataclass(frozen=True)
class GPSFix:
    x: float
    y: float
    height: float
    track: float

    @classmethod
    def simulate(cls, state: AircraftState, wind: WindProfile, time_s: float):
        speed, track = wind.ground_motion(state, time_s)
        if speed < 1e-6:
            return None
        return cls(-state.distance_m, state.cross_track_m, state.altitude_m, math.radians(track))


def fly_circuit(mission: Mission, config: RecoveryConfig,
                gps_available: Callable[[float], bool], sensors: SensorSuite | None = None) -> tuple[AircraftState, float] | None:
    """Fly from the abort state through climb, rectangle and final intercept."""
    approach = mission.attempts[-1]
    last = approach.samples[-1]
    aircraft = FixedWingAircraft(last.truth, wind=approach.wind)
    aircraft.time = last.time_s
    size = config.circuit_size_m
    intercept = -config.entry_m - size
    targets = [(size, 0), (size, size), (intercept, size), (intercept, 0)]
    leg = 0
    dt = 0.05
    while aircraft.time - last.time_s < config.timeout_s:
        state = aircraft.state
        if state.altitude_m <= 0:
            mission.outcome = "GROUND_CONTACT"
            return None
        fix = None
        stamp = aircraft.time
        if gps_available(aircraft.time):
            if sensors is None:
                fix = GPSFix.simulate(state, approach.wind, aircraft.time)
            else:
                reading = sensors.gps_fix(state, approach.wind, aircraft.time)
                if reading:
                    stamp, (position, ground) = reading
                    if math.hypot(*ground) > 1e-6:
                        fix = GPSFix(*position, math.atan2(ground[1], ground[0]))
        if fix is None:
            mission.outcome = "GPS_UNAVAILABLE"
            return None
        if leg < len(targets) and math.hypot(targets[leg][0] - fix.x, targets[leg][1] - fix.y) < 55:
            leg += 1
        if leg == len(targets):
            phase = "INTERCEPT"
            desired = math.atan2(-fix.y, 40)
            if fix.x >= -config.entry_m:
                if abs(fix.y) > 5 or abs(fix.track) > math.radians(10) or abs(fix.height - config.height_m) > 2:
                    mission.outcome = "REENTRY_REJECTED"
                    return None
                return state, aircraft.time
        else:
            phase = "CLIMB" if leg == 0 else "CIRCUIT"
            x, y = targets[leg]
            desired = math.atan2(y - fix.y, x - fix.x)
        error = math.degrees(wrap_angle(desired - fix.track))
        bank = max(-25, min(25, 1.5 * error))
        gamma = max(-5, min(7, 2 * (config.height_m - fix.height)))
        mission.recovery.append(dict(
            attempt=len(mission.attempts), time_s=aircraft.time, phase=phase, gps_s=stamp,
            along_m=fix.x, cross_m=fix.y, height_m=fix.height, bank_deg=bank, gamma_deg=gamma,
            evaluation_height_m=state.altitude_m, evaluation_distance_m=state.distance_m,
        ))
        aircraft.step(AircraftCommand(15, bank, gamma), dt)
    mission.outcome = "CIRCUIT_TIMEOUT"
    return None


def simulate_mission(wind: WindProfile, *, config: RecoveryConfig = RecoveryConfig(),
                     sensors: SensorSuite | None = None,
                     kalman: KalmanConfig | None = None,
                     calibrate_distance: bool = False,
                     transition_guard: bool = True,
                     mode: str = "filtered_vision", fov_deg: float = 90,
                     outage: tuple[float, float] | None = None,
                     gps_available: Callable[[float], bool] = lambda time_s: True) -> Mission:
    """Try a centered approach with optional recovery. All times are absolute."""
    mission = Mission()
    state, start = scenario_state("centered"), 0.0
    while True:
        run = run_approach(state, mode, wind=wind, compensate_wind=True, start_s=start,
                           monitor=config.monitor, renderer=camera_renderer(fov_deg), outage=outage,
                           sensors=sensors, kalman=kalman, calibrate_distance=calibrate_distance,
                           transition_guard=transition_guard and mode == "filtered_vision")
        mission.attempts.append(run)
        if run.termination is Termination.THRESHOLD_REACHED:
            mission.terminal = run_terminal_landing(run, config=LandingConfig(align_in_flare=True))
            mission.outcome = mission.terminal.outcome.value
            return mission
        if run.termination not in (Termination.GO_AROUND, Termination.NAVIGATION_UNAVAILABLE,
                                    Termination.INVALID_NAVIGATION):
            mission.outcome = run.termination.value
            return mission
        reentry = fly_circuit(mission, config, gps_available, sensors)
        if reentry is None:
            return mission
        if len(mission.attempts) > config.max_retries:
            mission.outcome = "GPS_CIRCUIT_COMPLETE"
            return mission
        state, start = reentry
