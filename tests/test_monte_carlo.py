"""Module 12.5A reproducibility and negative-scene integration."""

import pytest

from simulation.monte_carlo import evaluate, plan
from simulation.surface_scene import CONTROLS, SURFACES


@pytest.mark.parametrize("seed,blocks", [(-1, 1), (0, 0), (1, -1)])
def test_invalid_plan(seed, blocks):
    with pytest.raises(ValueError):
        plan(seed, blocks)


def test_replay_and_coverage():
    first = plan(125, 1)
    assert first == plan(125, 1)
    assert first != plan(126, 1)
    assert plan(125, 2)[:len(first)] == first
    assert tuple(t.scene.surface for t in first) == SURFACES + CONTROLS
    assert len({t.sensor_seed for t in first}) == len(first)


def test_varying_wind():
    for trial in plan(125, 1):
        wind = trial.wind
        assert wind.at(0) != wind.at(2)
        assert wind.at(1) == pytest.approx([(a + b) / 2 for a, b in zip(wind.at(0), wind.at(2))])


@pytest.mark.parametrize("index", [-2, -1])
def test_control_is_separate(tmp_path, index):
    row = evaluate(plan(125, 1)[index], tmp_path)
    assert row["control"] and row["false_poses"] == 0
    assert row["threshold_criteria_met"] is None
    assert row["termination"] == "NAVIGATION_UNAVAILABLE"
    assert (tmp_path / "approach.csv").exists()
