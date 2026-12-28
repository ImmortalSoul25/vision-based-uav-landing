"""Arrival check regression inputs and matched campaign integrity."""

import math

import pytest

from dynamics.aircraft_state import AircraftCommand, AircraftConfig
from estimation.state_estimator import NavigationState
from guidance.wind_guidance import VelocityMeasurement
from simulation.arrival import check_arrival, project_attitude
from simulation.closed_loop_approach import run_approach, scenario_state
from simulation.compare_closed_loop import _write_csv
from simulation.monte_carlo import plan
from simulation.robustness import extend, moderate
from simulation.robustness_report import audit_pair, wilson


@pytest.mark.parametrize("distance,heading,forward,right,speed,rate,command,expected", [
    # Seed 125 tar at 9.55 s and grass at 9.90 s, rounded measured inputs.
    (6.98488, 5.8745, 14.83789, 1.43913, 15.71663, -.053322, -8.31017, "Projected bank outside limit"),
    (6.92246, 7.2881, 15.07309, -.0749, 15.71465, -.005792, 1.05987, "Projected heading outside limit"),
    (7.5, 5, 15, 0, 15, 0, 0, None),
    (7.5, 5.01, 15, 0, 15, 0, 0, "Projected heading outside limit"),
    (7.51, 6, 15, 0, 15, 0, 0, None),
    (1, 0, 0, 0, 15, 0, 0, "No forward progress"),
])
def test_final_gate(distance, heading, forward, right, speed, rate, command, expected):
    nav = NavigationState(distance, 0, 2.5, math.radians(heading))
    velocity = VelocityMeasurement(forward, right, speed, -.08)
    assert check_arrival(nav, velocity, rate, AircraftCommand(15, command, -5),
                         AircraftConfig()) == expected


def test_constant_bank_analytic_turn():
    rate = 9.81 * math.tan(math.radians(-4)) / 15
    bank, heading = project_attitude(.1, rate, 15, -4, .4, AircraftConfig())
    assert bank == pytest.approx(-4)
    assert heading == pytest.approx(math.degrees(.1 + rate*.4))


def test_roll_response_and_heading_integral():
    bank, yaw = project_attitude(0, 0, 15, 12, .5, AircraftConfig())
    assert bank == pytest.approx(12*(1-math.exp(-1)))
    # Independent midpoint quadrature at 0.1 ms resolution.
    ref = sum(math.tan(math.radians(12*(1-math.exp(-(i+.5)/5000)))) for i in range(5000))
    assert yaw == pytest.approx(math.degrees(ref*.0001*9.81/15), abs=.002)


@pytest.mark.parametrize("rate,speed,time", [(math.nan, 15, .1), (0, 0, .1), (0, 15, -.1)])
def test_bad_projection(rate, speed, time):
    with pytest.raises(ValueError):
        project_attitude(0, rate, speed, 0, time, AircraftConfig())


def test_no_implicit_truth_fallback():
    with pytest.raises(ValueError, match="sensor telemetry"):
        run_approach(scenario_state("centered"), "filtered_vision", arrival_guard=True)


def test_wind_preserves_pilot_and_changes_on_retry():
    trial = plan(125, 1)[0]
    longer = extend(trial)
    for t in (0, 4.3, 11, 29.5, 30):
        assert longer.wind.at(t) == trial.wind.at(t)
    assert longer.wind.at(105) != longer.wind.at(106)
    assert moderate(longer).sensor_case == "noisy"
    assert moderate(longer).wind.at(105) == pytest.approx([x/2 for x in longer.wind.at(105)])


def test_small_sample_uncertainty():
    assert wilson(0, 40)[1] == pytest.approx(.08762, abs=1e-4)
    assert wilson(5, 5)[0] < .6
    with pytest.raises(ValueError):
        wilson(0, 0)


def test_replay_audit_rejects_changed_measurements(tmp_path):
    for policy in ("baseline", "guarded"):
        folder = tmp_path / policy / "0000"
        _write_csv(folder / "attempt_1.csv", [dict(time_s=0, render_ms=policy)])
        _write_csv(folder / "telemetry.csv", [dict(time_s=0, airspeed_mps=15)])
    audit_pair(tmp_path, "0000")
    _write_csv(tmp_path / "guarded/0000/telemetry.csv", [dict(time_s=0, airspeed_mps=14)])
    with pytest.raises(ValueError, match="sensors"):
        audit_pair(tmp_path, "0000")


def test_negative_control_with_gps_loss(tmp_path):
    from simulation.robustness import run_case
    trial = extend(plan(125, 1)[-1])
    rows = run_case((trial, tmp_path / "guarded/0006", True))
    assert len(rows) == 1
    assert rows[0]["commanded"] == rows[0]["poses"] == 0
    assert rows[0]["recovery"] == "GPS_UNAVAILABLE"


def test_no_visual_lock_after_circuit(tmp_path):
    from dataclasses import replace
    from dynamics.wind import WindProfile
    from simulation.robustness import run_case
    from simulation.robustness_report import read
    trial = replace(plan(127, 1)[-2], wind=WindProfile(), sensor_case="noisy",
                    offset_m=0, yaw_deg=0)
    folder = tmp_path / "guarded/0005"
    first, retry = run_case((trial, folder, True))
    assert first["recovery"] == "RETRY"
    assert retry["recovery"] == "GPS_CIRCUIT_COMPLETE"
    assert retry["start_s"] > first["end_s"]
    assert first["commanded"] == retry["commanded"] == 0
    assert {r["phase"] for r in read(folder / "recovery.csv")} == {"CLIMB", "CIRCUIT", "INTERCEPT"}
