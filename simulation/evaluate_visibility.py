"""Compare camera coverage on independently flown, compensated approaches."""

from pathlib import Path

from camera.camera_model import PinholeCamera
from simulation.camera_renderer import RunwayCameraRenderer
from simulation.closed_loop_approach import run_approach, scenario_state
from simulation.compare_closed_loop import _write_csv, save_approach
from simulation.compare_wind import TRIALS
from simulation.onboard_renderer import OnboardRunwayRenderer


def camera_renderer(fov_deg: float) -> OnboardRunwayRenderer:
    camera = PinholeCamera(horizontal_fov_deg=fov_deg)
    return OnboardRunwayRenderer(RunwayCameraRenderer(camera=camera))


def main():
    root = Path("results/visibility")
    rows = []
    for name in ("crosswind", "calm"):
        for fov in (70, 90):
            run = run_approach(scenario_state("centered"), "filtered_vision",
                               renderer=camera_renderer(fov), wind=TRIALS[name], compensate_wind=True)
            save_approach(root / f"{name}_{fov}.csv", run)
            accepted = [s for s in run.samples if s.correction_accepted]
            frames = [s for s in run.samples if s.camera_due]
            rows.append(dict(
                case=name, fov_deg=fov, frames=len(frames), accepted=len(accepted),
                last_correction_distance_m=accepted[-1].truth.distance_m if accepted else None,
                peak_age_s=max((s.observation_age_s or 0 for s in run.samples)),
                end_distance_m=run.samples[-1].truth.distance_m, outcome=run.termination.value,
            ))
            print(rows[-1], flush=True)
            _write_csv(root / "summary.csv", rows)


if __name__ == "__main__":
    main()
