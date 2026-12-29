"""Independent checks of the recovery timing and bank-estimation evaluation."""

import math

import pytest

from dynamics.wind import WindProfile
from simulation.recovery_report import screen
from simulation.recovery_response import RESPONSES, Response, bank_estimates, replay
from simulation.validate_recovery import PROFILES


def descent():
    trace = [dict(command_airspeed_mps=15, command_roll_deg=0, command_gamma_deg=-5),
             dict(time_s=0, truth_distance_m=15, truth_cross_track_m=0, truth_altitude_m=4,
                  truth_roll_deg=0, truth_yaw_deg=0, truth_gamma_deg=-5, truth_airspeed_mps=15)]
    climb = [dict(time_s=i*.05, bank_deg=0, gamma_deg=7) for i in range(50)]
    return trace, climb


@pytest.mark.parametrize("tau,delay", [(.8, 0), (1.2, 0), (.8, 2), (1.2, 5)])
def test_analytic_recovery(tau, delay):
    trace, climb = descent()
    result = replay(trace, climb, WindProfile(), Response("test", tau, delay))
    # For constant climb command, gamma(t) = 7 - 12 exp(-t/tau) degrees.
    low = delay*.05 + tau*math.log(12/7)
    # Forward speed stays between 15*cos(7 deg) and 15 m/s.
    assert 1-low-.026 < result["margin_s"] < 1.008-low+.026
    assert result["status"] == "resolved"


def test_delayed_command_reduces_margin():
    trace, climb = descent()
    ref = replay(trace, climb, WindProfile(), Response("test"))
    late = replay(trace, climb, WindProfile(), Response("delay", .8, 5))
    assert late["loss_m"]-ref["loss_m"] == pytest.approx(15*.25*math.sin(math.radians(5)))
    assert late["margin_s"] < ref["margin_s"]


def test_ground_contact_stops_replay():
    trace, climb = descent()
    trace[-1]["truth_altitude_m"] = .1
    row = replay(trace, climb, WindProfile(), Response("test"))
    assert row["status"] == "contact" and row["margin_s"] is None


def test_reject_inconsistent_replay():
    trace, climb = descent()
    climb[0].update(evaluation_height_m=4, evaluation_distance_m=20)
    with pytest.raises(ValueError, match="differs"):
        replay(trace, climb, WindProfile(), RESPONSES[0])
    with pytest.raises(ValueError, match="ended"):
        replay(trace, climb[:3], WindProfile(), Response("short"))


@pytest.mark.parametrize("tau,ticks", [(0, 1), (math.inf, 1), (.8, -1), (.8, 1.5)])
def test_invalid_response(tau, ticks):
    with pytest.raises(ValueError):
        Response("bad", tau, ticks)


def test_observer_uses_previous_command_without_truth():
    trace = [dict(time_s=0, command_roll_deg=10), dict(time_s=.05)]
    telemetry = [dict(time_s=t, airspeed_mps=15, yaw_rate=0) for t in (0, .05)]
    raw, estimate = bank_estimates(trace, telemetry)
    assert raw == 0
    assert estimate == pytest.approx(.8*10*(1-math.exp(-.1)))
    with pytest.raises(ValueError):
        bank_estimates(trace, telemetry[:1])


def test_require_complete_response_set():
    cases = [dict(campaign="a", trial="1", attempt="1", policy="p", response=p.name,
                  margin_s=.1, minimum_order="before", status="resolved") for p in RESPONSES]
    assert screen(cases)["all_before"]
    cases[-1].update(minimum_order="unresolved", margin_s=0.)
    assert not screen(cases)["all_before"]
    with pytest.raises(ValueError):
        screen(cases[:-1])


def test_delay_profiles_keep_gps_unchanged():
    base = PROFILES["reference"]
    assert all(s.gps == base.gps and s.gps.outage is None for s in PROFILES.values())
    assert PROFILES["combined"].attitude.delay == base.attitude.delay + 2
    assert PROFILES["combined"].camera.delay == base.camera.delay + 2
