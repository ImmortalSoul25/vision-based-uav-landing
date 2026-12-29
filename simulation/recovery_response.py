"""12.6B-E. Offline recovery response sensitivity and causal bank estimation."""

from dataclasses import dataclass
import json
import math
from pathlib import Path

from dynamics.aircraft_state import AircraftCommand, AircraftConfig, AircraftState
from dynamics.fixed_wing import FixedWingAircraft
from dynamics.wind import WindProfile
from simulation.audit_recovery import audit, climb_metrics, number
from simulation.robustness_report import read

DT = .05


@dataclass(frozen=True)
class Response:
    name: str
    tau_s: float = .8
    hold_ticks: int = 0

    def __post_init__(self):
        if not math.isfinite(self.tau_s) or self.tau_s <= 0 or (
                type(self.hold_ticks) is not int or self.hold_ticks < 0):
            raise ValueError("Invalid response or command delay")


RESPONSES = (Response("reference"), Response("slow", 1.2),
             Response("hold100", .8, 2), Response("hold250", .8, 5),
             Response("slow_hold250", 1.2, 5))


def bank_estimates(trace: list[dict], telemetry: list[dict], weight: float = .2) -> tuple[float, float]:
    """Return raw and observer bank (deg) at the final tick, with no truth input."""
    if not trace or not 0 < weight <= 1:
        raise ValueError("Need approach measurements and a valid correction weight")
    config = AircraftConfig()
    start = number(trace[0], "time_s")
    end = number(trace[-1], "time_s")
    readings = [r for r in telemetry if start <= number(r, "time_s") <= end]
    if len(readings) != len(trace):
        raise ValueError("Incomplete attitude telemetry")
    estimate = None
    for i, (tick, sensor) in enumerate(zip(trace, readings)):
        now = number(tick, "time_s")
        if abs(now-number(sensor, "time_s")) > 1e-7:
            raise ValueError("Attitude clock mismatch")
        speed = number(sensor, "airspeed_mps")
        if speed <= 0:
            raise ValueError("Invalid airspeed")
        raw = math.degrees(math.atan(speed*number(sensor, "yaw_rate") / config.gravity))
        if estimate is None:
            estimate = raw
        else:
            previous = trace[i-1]
            dt = now-number(previous, "time_s")
            if abs(dt-DT) > 1e-7:
                raise ValueError("Missing command tick")
            cmd = number(previous, "command_roll_deg")
            predicted = cmd + (estimate-cmd)*math.exp(-dt/config.tau_roll)
            estimate = predicted + weight*(raw-predicted)
    return raw, estimate


def replay(trace: list[dict], climb: list[dict], wind: WindProfile, response: Response) -> dict:
    """Replay initial climb commands with fixed logged inputs and changed response.

    Hold the previous approach command during transport delay. End after both
    threshold crossing and a bracketed height minimum, or on ground contact.
    """
    if len(trace) < 2 or not climb:
        raise ValueError("Missing approach command or climb")
    end, prev = trace[-1], trace[-2]
    state = AircraftState(number(end, "truth_distance_m"), number(end, "truth_cross_track_m"),
                          number(end, "truth_altitude_m"), number(end, "truth_airspeed_mps"),
                          *(math.radians(number(end, k)) for k in
                            ("truth_roll_deg", "truth_gamma_deg", "truth_yaw_deg")))
    aircraft = FixedWingAircraft(state, AircraftConfig(tau_gamma=response.tau_s), wind=wind)
    aircraft.time = number(end, "time_s")
    previous = AircraftCommand(*(number(prev, k) for k in
                                 ("command_airspeed_mps", "command_roll_deg", "command_gamma_deg")))
    rows = []
    max_diff = 0.
    for i, logged in enumerate(climb):
        if abs(number(logged, "time_s")-aircraft.time) > 1e-7:
            raise ValueError("Recovery clock mismatch")
        s = aircraft.state
        if response == RESPONSES[0]:
            max_diff = max(max_diff, abs(s.distance_m-number(logged, "evaluation_distance_m")),
                           abs(s.altitude_m-number(logged, "evaluation_height_m")))
            if max_diff > 1e-6:
                raise ValueError("Reference replay differs from logged recovery")
        if s.altitude_m <= 0:
            return dict(status="contact", min_height_m=s.altitude_m, loss_m=state.altitude_m-s.altitude_m,
                        margin_s=None, minimum_order="contact", reference_error_m=None)
        rows.append(dict(time_s=aircraft.time, evaluation_height_m=s.altitude_m,
                         evaluation_distance_m=s.distance_m))
        if s.distance_m <= 0 and i >= 2 and s.altitude_m > rows[-2]["evaluation_height_m"]:
            m = climb_metrics(rows)
            return dict(status="resolved", min_height_m=m["min_height_m"], loss_m=m["loss_m"],
                        margin_s=m["margin_s"], minimum_order=m["minimum_order"],
                        reference_error_m=max_diff if response == RESPONSES[0] else None)
        j = i-response.hold_ticks
        # The simulation's fly_circuit uses a constant 15 m/s command.
        command = previous if j < 0 else AircraftCommand(
            15, number(climb[j], "bank_deg"), number(climb[j], "gamma_deg"))
        aircraft.step(command, DT)
    raise ValueError("Climb ended before minimum and threshold could be evaluated")


def evaluate(root: Path) -> tuple[list[dict], list[dict]]:
    scenarios = json.loads((root / "inputs.json").read_text())["scenarios"]
    events = audit(root)
    sensitivity = []
    for event in events:
        policy, trial, attempt = event["policy"], event["trial"], event["attempt"]
        folder = root / policy / trial
        trace = read(folder / f"attempt_{attempt}.csv")
        climb = [r for r in read(folder / "recovery.csv")
                 if r["attempt"] == attempt and r["phase"] == "CLIMB"]
        raw, observer = bank_estimates(trace, read(folder / "telemetry.csv"))
        truth = number(trace[-1], "truth_roll_deg")
        event.update(observer_error_deg=observer-truth, raw_bank_deg=raw,
                     observed_bank_deg=observer, truth_bank_deg=truth)
        wind = WindProfile(**scenarios[int(trial)]["wind"])
        for response in RESPONSES:
            result = replay(trace, climb, wind, response)
            if response == RESPONSES[0] and abs(result["margin_s"]-event["margin_s"]) > 1e-6:
                raise ValueError("Reference timing mismatch")
            sensitivity.append(dict(campaign=root.name, trial=trial, attempt=attempt,
                                    policy=policy, reason=event["reason"], response=response.name,
                                    **result))
    return events, sensitivity
