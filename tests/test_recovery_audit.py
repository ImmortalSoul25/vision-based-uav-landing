"""Offline 12.6A timing, sensor and log-integrity regression tests."""

import math

import pytest

from simulation.audit_recovery import audit, climb_metrics, decision_errors
from simulation.compare_closed_loop import _write_csv


def climb(distance=1.5):
    return [dict(time_s=100+i*.05, evaluation_distance_m=distance-i,
                 evaluation_height_m=h, phase="CLIMB", attempt=2)
            for i, h in enumerate([3, 2.8, 2.6, 2.5, 2.55, 2.7])]


@pytest.mark.parametrize("distance,order", [(1.5, "after"), (3., "unresolved"),
                                            (4., "unresolved"), (4.5, "before")])
def test_interpolated_margin(distance, order):
    m = climb_metrics(climb(distance))
    assert m["margin_s"] == pytest.approx(.05*(distance-3))
    assert m["minimum_order"] == order
    assert m["loss_m"] == pytest.approx(.5)


@pytest.mark.parametrize("rows", [[], climb(6), climb()[:4], climb()[::2], climb(math.nan)])
def test_bad_trace(rows):
    with pytest.raises(ValueError):
        climb_metrics(rows)


def test_link_retry_and_exclude_navigation_loss(tmp_path):
    folder = tmp_path / "feedback/0001"
    event = dict(trial="0001", policy="feedback", attempt=2, outcome="GO_AROUND",
                 reason="Unstable final track", recovery="GPS_CIRCUIT_COMPLETE", end_s=100)
    _write_csv(tmp_path / "attempts.csv", [dict(event, attempt=1, outcome="NAVIGATION_UNAVAILABLE"), event])
    end = dict(time_s=100, observation_age_s=.4, termination=event["outcome"],
               termination_reason=event["reason"], truth_roll_deg=1, truth_altitude_m=3,
               truth_distance_m=1.5, guidance_distance_m=1.2, truth_cross_track_m=-.6,
               guidance_cross_track_m=-.5)
    sensor = dict(time_s=100, gps_s=99.8, airspeed_mps=15, yaw_rate=0)
    _write_csv(folder / "attempt_2.csv", [end])
    _write_csv(folder / "telemetry.csv", [sensor])
    _write_csv(folder / "recovery.csv", [dict(r, attempt=1) for r in climb(4.5)] + climb())
    row, = audit(tmp_path)
    assert row["minimum_order"] == "after"
    assert row["distance_error_m"] == pytest.approx(-.3)
    assert row["cross_error_m"] == pytest.approx(.1)
    assert row["bank_error_deg"] == -1
    assert row["gps_age_s"] == pytest.approx(.2)
    with pytest.raises(ValueError, match="clock"):
        decision_errors(end, dict(sensor, time_s=99))
    _write_csv(folder / "telemetry.csv", [sensor, sensor])
    with pytest.raises(ValueError, match="Inconsistent"):
        audit(tmp_path)
