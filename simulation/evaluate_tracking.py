"""Paired controller trials with continuous, noisy GPS and bounded recovery."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import json
from pathlib import Path

from guidance.lateral_prediction import LateralPrediction
from simulation.compare_closed_loop import _write_csv
from simulation.monte_carlo import Trial, plan
from simulation.robustness import extend, moderate, run_case


def execute(job: tuple[Trial, Path, float, bool]) -> list[dict]:
    trial, path, noise, candidate = job
    return run_case((trial, path, True), gps_noise_scale=noise,
                    lateral=LateralPrediction() if candidate else None)


def campaign(seed: int, blocks: int, workers: int, profile: str) -> None:
    """Same input draws for both controllers. Never introduce a GPS outage."""
    trials = [extend(t) for t in plan(seed, blocks)]
    if profile == "full":
        trials = [replace(t, sensor_case="noisy") for t in trials]
    else:
        trials = [moderate(t) for t in trials]
    noise = 2.0 if profile == "scatter" else 1.0
    root = Path("results/tracking") / f"{seed}_{blocks}_{profile}"
    root.mkdir(parents=True, exist_ok=True)
    manifest = dict(gps_noise_scale=noise, controller=asdict(LateralPrediction()),
                    scenarios=[asdict(t) for t in trials])
    (root / "inputs.json").write_text(json.dumps(manifest), encoding="utf-8")
    jobs = [(t, root / name / f"{i:04d}", noise, name == "feedback")
            for i, t in enumerate(trials) for name in ("guarded", "feedback")]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(execute, jobs):
            rows.extend(result)
            _write_csv(root / "attempts.csv", rows)
            print(result[0]["trial"], result[0]["policy"], result[0]["reason"],
                  result[-1]["outcome"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--blocks", type=int, default=1)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--profile", choices=("moderate", "full", "scatter"), default="moderate")
    args = parser.parse_args()
    campaign(args.seed, args.blocks, args.workers, args.profile)
