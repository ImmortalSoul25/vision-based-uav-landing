"""Replay deterministic perception faults in the simulated approach loop."""

import argparse
from dataclasses import dataclass, replace
from pathlib import Path

from guidance.controller import GuidanceConfig
from guidance.test_guidance import SCENARIOS
from perception.hybrid_perception import PerceptionMode, PerceptionResult
from simulation.closed_loop_approach import ApproachRun, NavigationMode, run_approach, scenario_state
from simulation.compare_closed_loop import _write_csv, plot_comparison, save_approach, summarize


@dataclass(frozen=True)
class FaultCase:
    """Schedule dropped results and cross-track offsets by 10 Hz camera slot."""

    dropped_slots: tuple[int, ...] = ()
    biased_slot: int | None = None
    cross_track_bias_m: float = 0.0

    def apply(self, slot: int, result: PerceptionResult) -> tuple[PerceptionResult, str]:
        """Transform a detector result without access to the aircraft state."""
        if slot in self.dropped_slots:
            return PerceptionResult(PerceptionMode.LOST, reason="Injected measurement loss"), "drop"
        if slot != self.biased_slot:
            return result, ""
        if not result.has_pose:
            return result, "bias_skipped_no_pose"
        pose = result.pose.copy()
        pose["cross_track_error_m"] += self.cross_track_bias_m
        return replace(result, pose=pose), "cross_track_bias"


CASES = {
    "nominal": FaultCase(),
    "intermittent": FaultCase(dropped_slots=(30, 32, 34)),
    "short_loss": FaultCase(dropped_slots=tuple(range(30, 36))),
    "sustained_loss": FaultCase(dropped_slots=tuple(range(30, 45))),
    "large_outlier": FaultCase(biased_slot=30, cross_track_bias_m=8.0),
    "plausible_bias": FaultCase(biased_slot=30, cross_track_bias_m=1.2),
}
OUTPUT_ROOT = Path("results/approach_failures")


def fault_metrics(run: ApproachRun) -> dict:
    """Describe fault exposure and the next healthy accepted filter correction."""
    scheduled = [sample for sample in run.samples if sample.measurement_fault]
    biased = [sample for sample in scheduled if sample.measurement_fault == "cross_track_bias"]
    last_fault_time = scheduled[-1].time_s if scheduled else None
    recovery = next((
        sample for sample in run.samples
        if last_fault_time is not None
        and sample.time_s > last_fault_time
        and sample.correction_accepted is True
    ), None)
    bias_sample = biased[0] if biased else None
    return dict(
        injected_drops=sum(sample.measurement_fault == "drop" for sample in scheduled),
        bias_applied=bool(biased),
        bias_skipped_no_pose=any(
            sample.measurement_fault == "bias_skipped_no_pose" for sample in scheduled
        ),
        bias_accepted_by_filter=None if bias_sample is None else bias_sample.correction_accepted,
        bank_at_bias_deg=(
            bias_sample.command.roll_deg
            if bias_sample is not None and bias_sample.command is not None else None
        ),
        cross_track_input_error_at_bias_m=(
            bias_sample.navigation.cross_track - bias_sample.truth.cross_track_m
            if bias_sample is not None and bias_sample.command is not None else None
        ),
        first_clean_correction_after_fault_s=recovery.time_s if recovery is not None else None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=SCENARIOS, default="centered")
    parser.add_argument("--case", choices=[*CASES, "all"], default="all")
    args = parser.parse_args()
    cases = CASES if args.case == "all" else {args.case: CASES[args.case]}
    config = GuidanceConfig()
    initial = scenario_state(args.scenario)
    truth = run_approach(initial, NavigationMode.GROUND_TRUTH, guidance_config=config)
    for name, case in cases.items():
        runs = {NavigationMode.GROUND_TRUTH: truth}
        for mode in (NavigationMode.RAW_VISION, NavigationMode.FILTERED_VISION):
            runs[mode] = run_approach(
                initial, mode, guidance_config=config, measurement_fault=case.apply,
            )
        directory = OUTPUT_ROOT / args.scenario / name
        common_end = min(run.samples[-1].time_s for run in runs.values())
        rows = []
        for mode, run in runs.items():
            save_approach(directory / f"{mode.value}.csv", run)
            row = dict(
                mode=mode.value, **summarize(run, config, common_end), **fault_metrics(run),
            )
            rows.append(row)
            print(
                f"{name}/{mode.value}: {run.termination.value} at "
                f"{row['duration_s']:.2f} s, criteria={row['threshold_criteria_met']}"
            )
        _write_csv(directory / "summary.csv", rows)
        plot_comparison(runs, config, directory / "evaluation.png")


if __name__ == "__main__":
    main()
