"""Simulation-only lateral feedback and go-around evaluation."""

import math

import pytest

from guidance.lateral_prediction import LateralPrediction
from simulation.closed_loop_approach import run_approach, scenario_state
from simulation.compare_closed_loop import _write_csv
from simulation.evaluate_tracking import execute
from simulation.monte_carlo import plan
from simulation.robustness import extend, moderate
from simulation.tracking_report import first_climb


def feedback(**changes):
    values = dict(cross_m=0., distance_m=100., forward=15., right=0.,
                  gps_age_s=0., yaw_rate=0., speed=15., tau=.5, gravity=9.81, max_bank_deg=25.)
    return LateralPrediction().compute(**{**values, **changes})


@pytest.mark.parametrize("key,value", [
    ("forward", 0), ("speed", -1), ("gps_age_s", -.1), ("tau", 0),
    ("yaw_rate", math.nan), ("cross_m", math.inf), ("max_bank_deg", 90)])
def test_bad_feedback(key, value):
    with pytest.raises(ValueError):
        feedback(**{key: value})


def test_limits_and_symmetry():
    assert feedback() == (0, False)
    assert feedback(cross_m=100)[0] == -25
    assert feedback(cross_m=-100)[0] == 25
    assert feedback(cross_m=100, distance_m=6)[0] == -4
    assert feedback(right=1)[0] == -feedback(right=-1)[0]


@pytest.mark.parametrize("kwargs", [{"gate_m": 0}, {"pole_per_s": math.inf}, {"final_bank_deg": 90}])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        LateralPrediction(**kwargs)


def test_age_correction():
    assert feedback(yaw_rate=.03, gps_age_s=.2)[0] == pytest.approx(
        feedback(yaw_rate=.03, right=.09)[0])


def test_pole_response():
    bank, _ = feedback(cross_m=.2, right=.1, yaw_rate=.01)
    u = 9.81*math.tan(math.radians(bank))
    assert u == pytest.approx(-(.5*1.4**3*.2 + 1.5*1.4**2*.1 + 1.1*.15))


def test_corridor_finite_roll_lag():
    assert feedback(distance_m=21, cross_m=1.2)[1]
    assert feedback(distance_m=21, cross_m=-1.2)[1]
    assert not feedback(distance_m=21, cross_m=.9)[1]
    assert not feedback(distance_m=36, cross_m=2)[1]
    assert not feedback(distance_m=20, cross_m=2)[1]  # Existing monitor now owns decision.


def test_corridor_bound_against_numerical_integration():
    # Integrate d(v)/dt = a, tau*d(a)/dt = u-a at full left bank.
    a, v, y, dt = .3, .2, 0., .0001
    for _ in range(5000):
        y += v*dt
        v += a*dt
        a += (-9.81*math.tan(math.radians(25))-a)*dt/.5
    args = dict(distance_m=27.5, right=.2, yaw_rate=.02)
    assert feedback(cross_m=1-y+.001, **args)[1]
    assert not feedback(cross_m=1-y-.001, **args)[1]


def test_requires_monitored_navigation():
    with pytest.raises(ValueError, match="arrival guard"):
        run_approach(scenario_state("centered"), "filtered_vision", lateral=LateralPrediction())


def test_separate_climb_minima(tmp_path):
    path = tmp_path / "recovery.csv"
    _write_csv(path, [dict(attempt=i, phase=phase, evaluation_height_m=h,
                           evaluation_distance_m=2-10*t, time_s=t)
                      for i, phase, h, t in [(1, "CLIMB", 3, 0), (1, "CLIMB", 2.5, .3),
                                             (1, "CIRCUIT", 2, 5), (2, "CLIMB", 1, 10)]])
    assert first_climb(path, "1") == dict(low_m=2.5, loss_m=.5, delay_s=.3, distance_at_low_m=-1)


def test_guarded_negative_scene_with_gps_scatter(tmp_path):
    trial = moderate(extend(plan(129, 1)[-1]))
    rows = execute((trial, tmp_path / "feedback/0006", 2., True))
    assert all(r["poses"] == r["commanded"] == 0 for r in rows)
    assert len(rows) <= 2


def test_replay_positive_strip(tmp_path):
    # Matched seed-128 replay from the original cross-track failure set.
    trial = moderate(extend(plan(128, 1)[0]))
    rows = execute((trial, tmp_path / "feedback/0000", 1., True))
    assert len(rows) == 1
    assert rows[0]["outcome"] == "ACCEPTED"
    assert abs(rows[0]["cross_m"]) <= 1
    assert rows[0]["max_command_age_s"] <= .9000001
