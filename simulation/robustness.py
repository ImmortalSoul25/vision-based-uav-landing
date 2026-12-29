"""Matched first approaches and a bounded simulated GPS retry for the candidate."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
from random import Random

import cv2

from dynamics.wind import WindProfile
from guidance.controller import GuidanceConfig
from guidance.lateral_prediction import LateralPrediction
from perception.hybrid_perception import HybridPerception, PerceptionConfig
from simulation.closed_loop_approach import Termination, run_approach, scenario_state
from simulation.compare_closed_loop import _write_csv, save_approach, summarize
from simulation.evaluate_sensors import CASES
from simulation.monte_carlo import Trial, plan
from simulation.onboard_renderer import OnboardRunwayRenderer
from simulation.recovery import Mission, RecoveryConfig, fly_circuit
from simulation.sensors import SensorConfig, SensorSuite
from simulation.surface_scene import CONTROLS, SurfaceRenderer


def extend(trial: Trial) -> Trial:
    """Retain pilot samples exactly and keep wind varying through both circuits."""
    rng = Random(trial.sensor_seed + 2**32)
    later = tuple((t, rng.uniform(-3, 3), rng.uniform(-3, 3)) for t in range(32, 363, 2))
    return replace(trial, wind=replace(trial.wind, knots=trial.wind.knots + later))


def run_case(job: tuple[Trial, Path, bool], *, lateral: LateralPrediction | None = None,
             gps_noise_scale: float = 1.0, sensor_config: SensorConfig | None = None) -> list[dict]:
    """Reuse one scene, GPS stream and absolute clock through recovery."""
    cv2.setNumThreads(1)
    trial, folder, guarded = job
    renderer = SurfaceRenderer(trial.scene)
    pipeline = HybridPerception(renderer.camera.K, PerceptionConfig(use_surroundings=True))
    sensor = sensor_config if sensor_config is not None else CASES[trial.sensor_case]
    sensors = SensorSuite(replace(sensor, seed=trial.sensor_seed,
                                  position_std_m=sensor.position_std_m * gps_noise_scale,
                                  velocity_std_mps=sensor.velocity_std_mps * gps_noise_scale))
    state = replace(scenario_state("centered"), cross_track_m=trial.offset_m,
                    yaw_rad=math.radians(trial.yaw_deg))
    config = RecoveryConfig()
    guidance = GuidanceConfig()
    start = 0.0
    mission = Mission()
    rows = []
    for attempt in range(1, config.max_retries + 2):
        run = run_approach(state, "filtered_vision", guidance_config=guidance,
                           wind=trial.wind, compensate_wind=True, sensors=sensors,
                           renderer=OnboardRunwayRenderer(renderer), process_image=pipeline.process,
                           monitor=config.monitor, transition_guard=True, start_s=start,
                           arrival_guard=guarded, lateral=lateral)
        mission.attempts.append(run)
        save_approach(folder / f"attempt_{attempt}.csv", run)
        final = run.samples[-1]
        metrics = summarize(run, guidance, final.time_s)
        control = trial.scene.surface in CONTROLS
        accepted = metrics["threshold_criteria_met"]
        outcome = run.termination.value
        if control:
            outcome = "FALSE_POSE" if any(s.raw_pose is not None for s in run.samples) else "NO_POSE"
        elif run.termination is Termination.THRESHOLD_REACHED:
            outcome = "ACCEPTED" if accepted else "OUTSIDE_LIMITS"
        last = next((s for s in reversed(run.samples) if s.navigation and s.velocity), None)
        row = dict(trial=folder.name, policy=folder.parent.name, attempt=attempt,
                   surface=trial.scene.surface, lighting=trial.scene.lighting,
                   sensor=trial.sensor_case, control=control, outcome=outcome,
                   reason=run.reason, recovery="", start_s=start, end_s=final.time_s,
                   last_heading_deg=math.degrees(last.navigation.yaw) if last else None,
                   last_track_deg=math.degrees(math.atan2(last.velocity.right, last.velocity.forward))
                   if last else None, roll_deg=final.truth.roll_deg, yaw_deg=final.truth.yaw_deg,
                   cross_m=final.truth.cross_track_m, height_m=final.truth.altitude_m,
                   max_command_age_s=max((s.observation_age_s for s in run.samples
                                          if s.command and s.observation_age_s is not None), default=None),
                   poses=sum(s.raw_pose is not None for s in run.samples),
                   commanded=sum(s.command is not None for s in run.samples))
        rows.append(row)
        # Never use surface labels to decide whether to fly a circuit.
        if not guarded or run.termination not in (Termination.GO_AROUND,
                Termination.NAVIGATION_UNAVAILABLE, Termination.INVALID_NAVIGATION):
            break
        entry = fly_circuit(mission, config, lambda _: True, sensors)
        if entry is None:
            row["recovery"] = mission.outcome
            break
        if attempt > config.max_retries:
            row["recovery"] = "GPS_CIRCUIT_COMPLETE"
            break
        row["recovery"] = "RETRY"
        state, start = entry
    if mission.recovery:
        _write_csv(folder / "recovery.csv", mission.recovery)
    if sensors.log:
        _write_csv(folder / "telemetry.csv", sensors.log)
    _write_csv(folder / "scores.csv", rows)
    return rows


def moderate(trial: Trial) -> Trial:
    """Separate diagnostic stratum with half-amplitude wind and no scheduled outage."""
    wind = replace(trial.wind, gust_right_mps=trial.wind.gust_right_mps / 2,
                   knots=tuple((t, x/2, y/2) for t, x, y in trial.wind.knots))
    return replace(trial, wind=wind, sensor_case="noisy")


def campaign(seed: int, blocks: int, workers: int, nominal: bool = False,
             reduced: bool = False) -> None:
    """Keep pilot and independent evaluations in separate directories."""
    if workers < 1:
        raise ValueError("Expected positive worker count")
    trials = [extend(t) for t in plan(seed, blocks)]
    if nominal:
        trials = [replace(t, scene=replace(t.scene, lighting="day"), wind=WindProfile(),
                          sensor_case="noisy", offset_m=0, yaw_deg=0) for t in trials]
    if reduced:
        trials = [moderate(t) for t in trials]
    suffix = "_nominal" if nominal else "_moderate" if reduced else ""
    root = Path("results/robustness") / f"{seed}_{blocks}{suffix}"
    root.mkdir(parents=True, exist_ok=True)
    (root / "plan.json").write_text(json.dumps([asdict(t) for t in trials]), encoding="utf-8")
    jobs = [(trial, root / policy / f"{i:04d}", policy == "guarded")
            for i, trial in enumerate(trials) for policy in ("baseline", "guarded")]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for result in executor.map(run_case, jobs):
            rows.extend(result)
            _write_csv(root / "attempts.csv", rows)
            print(result[0]["trial"], result[0]["policy"], [r["outcome"] for r in result], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--blocks", type=int, default=1)
    parser.add_argument("--workers", type=int, default=2)
    profiles = parser.add_mutually_exclusive_group()
    profiles.add_argument("--moderate", action="store_true",
                          help="Half wind amplitude and noisy sensors without scheduled outage")
    profiles.add_argument("--nominal", action="store_true",
                        help="Centered daylight, calm wind, noisy delayed sensors")
    args = parser.parse_args()
    campaign(args.seed, args.blocks, args.workers, args.nominal, args.moderate)
