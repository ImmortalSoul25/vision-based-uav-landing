"""Module 12.5A. Stratified, replayable first-approach experiments."""

import argparse
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
from random import Random

from dynamics.wind import WindProfile
from guidance.controller import GuidanceConfig
from perception.hybrid_perception import HybridPerception, PerceptionConfig
from simulation.closed_loop_approach import run_approach, scenario_state
from simulation.compare_closed_loop import _write_csv, save_approach, summarize
from simulation.evaluate_sensors import CASES
from simulation.onboard_renderer import OnboardRunwayRenderer
from simulation.recovery import RecoveryConfig
from simulation.sensors import SensorSuite
from simulation.surface_scene import CONTROLS, LIGHTING, SURFACES, Scene, SurfaceRenderer


@dataclass(frozen=True)
class Trial:
    scene: Scene
    offset_m: float
    yaw_deg: float
    wind: WindProfile
    sensor_case: str
    sensor_seed: int


def plan(seed: int, blocks: int) -> list[Trial]:
    """Each independent block includes every target and both negative controls."""
    if seed < 0 or blocks < 1:
        raise ValueError("Expected nonnegative seed and positive block count")
    rng = Random(seed)
    trials = []
    for _ in range(blocks):
        for surface in SURFACES + CONTROLS:
            scene = Scene(surface, rng.choice(LIGHTING), rng.getrandbits(31))
            knots = tuple((t, rng.uniform(-3, 3), rng.uniform(-3, 3))
                          for t in range(0, 31, 2))
            wind = WindProfile(knots=knots, start_s=rng.uniform(2, 9),
                               duration_s=rng.uniform(1, 3),
                               gust_right_mps=rng.uniform(-2, 2))
            case = rng.choice(("noisy", "camera_loss", "gps_loss", "air_loss"))
            trials.append(Trial(scene, rng.uniform(-2, 2), rng.uniform(-5, 5),
                                wind, case, rng.getrandbits(31)))
    return trials


def evaluate(trial: Trial, folder: Path) -> dict:
    """Score one monitored approach. Scene labels are used only for evaluation."""
    renderer = SurfaceRenderer(trial.scene)
    pipeline = HybridPerception(renderer.camera.K, PerceptionConfig(use_surroundings=True))
    sensors = SensorSuite(replace(CASES[trial.sensor_case], seed=trial.sensor_seed))
    initial = replace(scenario_state("centered"), cross_track_m=trial.offset_m,
                      yaw_rad=math.radians(trial.yaw_deg))
    config = GuidanceConfig()
    run = run_approach(initial, "filtered_vision", guidance_config=config,
                       wind=trial.wind, compensate_wind=True, sensors=sensors,
                       renderer=OnboardRunwayRenderer(renderer), process_image=pipeline.process,
                       monitor=RecoveryConfig().monitor, transition_guard=True)
    save_approach(folder / "approach.csv", run)
    if sensors.log:
        _write_csv(folder / "telemetry.csv", sensors.log)
    metrics = summarize(run, config, run.samples[-1].time_s)
    control = trial.scene.surface in CONTROLS
    if control:
        metrics["threshold_criteria_met"] = None
    return dict(trial=folder.name, surface=trial.scene.surface, lighting=trial.scene.lighting,
                sensor=trial.sensor_case, control=control,
                false_poses=sum(s.raw_pose is not None for s in run.samples) if control else None,
                max_command_age_s=max((s.observation_age_s for s in run.samples
                                       if s.command is not None and s.observation_age_s is not None),
                                      default=None), **metrics)


def campaign(seed: int, blocks: int) -> None:
    """Persist inputs before execution and checkpoint results after each approach."""
    trials = plan(seed, blocks)
    root = Path("results/monte_carlo") / f"{seed}_{blocks}"
    root.mkdir(parents=True, exist_ok=True)
    (root / "plan.json").write_text(json.dumps([asdict(t) for t in trials], indent=2),
                                    encoding="utf-8")
    rows = []
    for index, trial in enumerate(trials):
        row = evaluate(trial, root / f"{index:04d}")
        rows.append(row)
        _write_csv(root / "summary.csv", rows)
        print(index, row["surface"], row["termination"], row["reason"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=125)
    parser.add_argument("--blocks", type=int, default=1)
    args = parser.parse_args()
    campaign(args.seed, args.blocks)
