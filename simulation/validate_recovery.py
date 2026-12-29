"""12.6E-F. Matched closed-loop timing experiments with continuous GPS."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import json
from pathlib import Path

from guidance.lateral_prediction import LateralPrediction
from simulation.compare_closed_loop import _write_csv
from simulation.evaluate_sensors import NOISY
from simulation.monte_carlo import Trial, plan
from simulation.robustness import extend, moderate, run_case

ROOT = Path("results/recovery_validation")
# Additional delays in 50 ms ticks. Preserve warm start and existing freshness checks.
ATTITUDE = replace(NOISY.attitude, delay=2)
CAMERA = replace(NOISY.camera, delay=NOISY.camera.delay + 2)
PROFILES = {
    "reference": NOISY,
    "attitude": replace(NOISY, attitude=ATTITUDE),
    "processing": replace(NOISY, camera=CAMERA),
    "combined": replace(NOISY, attitude=ATTITUDE, camera=CAMERA),
}


def execute(job: tuple[Trial, Path, str]) -> list[dict]:
    trial, folder, profile = job
    return run_case((trial, folder, True), lateral=LateralPrediction(),
                    sensor_config=PROFILES[profile])


def campaign(seed: int, workers: int) -> None:
    """One block at moderate wind and an independent block at full amplitude."""
    draws = plan(seed, 2)
    trials = [moderate(extend(t)) if i < len(draws)//2
              else replace(extend(t), sensor_case="noisy") for i, t in enumerate(draws)]
    root = ROOT / str(seed)
    root.mkdir(parents=True, exist_ok=True)
    manifest = dict(seed=seed, profiles={k: asdict(v) for k, v in PROFILES.items()},
                    scenarios=[asdict(t) for t in trials])
    (root / "inputs.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    jobs = [(t, root / p / f"{i:04d}", p) for i, t in enumerate(trials) for p in PROFILES]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for scores in pool.map(execute, jobs):
            rows.extend(scores)
            _write_csv(root / "attempts.csv", rows)
            print(scores[0]["trial"], scores[0]["policy"], scores[0]["reason"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1260)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    campaign(args.seed, args.workers)
