
import argparse
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from estimation.state_estimator import (
    NavigationState,
    MotionMeasurement,
    StateEstimator,
    EstimatorStatus,
    wrap_angle
)

from simulation.evaluate_dynamic_perception import (
    reconstruct_state,
    create_record,
    save_records,
    simulate,
    SCENARIOS,
    OnboardCamera,
    OnboardRunwayRenderer,
    HybridPerception,
    PerceptionConfig
)


VARIABLES = [
    "distance",
    "cross_track",
    "altitude",
    "yaw"
]


# -----------------------------------------
# Convert perception output to estimator input
# -----------------------------------------

def perception_to_measurement(result):

    if not result.has_pose:
        return None

    pose = result.pose

    return NavigationState(
        distance=pose["distance_to_threshold_m"],
        cross_track=pose["cross_track_error_m"],
        altitude=pose["altitude_m"],
        yaw=np.deg2rad(pose["yaw_deg"])
    )


# -----------------------------------------
# Simulated motion telemetry
# -----------------------------------------

def create_motion_measurement(previous, current):

    dt = current["time"] - previous["time"]

    if dt <= 0:
        raise ValueError("Invalid telemetry interval")

    previous_yaw = np.deg2rad(previous["yaw"])
    current_yaw = np.deg2rad(current["yaw"])

    yaw_change = wrap_angle(
        current_yaw - previous_yaw
    )

    yaw_rate = yaw_change / dt

    return MotionMeasurement(
        airspeed=previous["airspeed"],
        gamma=np.deg2rad(previous["gamma"]),
        yaw_rate=yaw_rate
    )


# -----------------------------------------
# Store estimator output
# -----------------------------------------

def add_estimator_record(
    record,
    estimator,
    accepted,
    estimation_ms
):

    record.update({
        "filtered_distance": np.nan,
        "filtered_cross_track": np.nan,
        "filtered_altitude": np.nan,
        "filtered_yaw": np.nan,

        "estimator_status": estimator.status.value,

        "time_since_update":
            estimator.time_since_update
            if estimator.initialized else np.nan,

        "measurement_accepted": accepted,

        "accepted_measurements":
            estimator.accepted_measurements,

        "rejected_measurements":
            estimator.rejected_measurements,

        "estimation_ms": estimation_ms
    })

    state = estimator.state

    if state is not None:

        record.update({
            "filtered_distance": state.distance,
            "filtered_cross_track": state.cross_track,
            "filtered_altitude": state.altitude,
            "filtered_yaw": np.rad2deg(state.yaw)
        })

    record["total_ms"] += estimation_ms

    return record


# -----------------------------------------
# Error calculation
# -----------------------------------------

def calculate_errors(actual, estimated, variable):

    errors = np.asarray(estimated) - np.asarray(actual)

    if variable == "yaw":
        errors = (errors + 180) % 360 - 180

    return errors


def rmse(errors):

    errors = np.asarray(errors, dtype=float)
    errors = errors[np.isfinite(errors)]

    if len(errors) == 0:
        return np.nan

    return np.sqrt(np.mean(errors ** 2))


# -----------------------------------------
# Performance evaluation
# -----------------------------------------

def print_estimation_metrics(records, estimator):

    statuses = np.array([
        r["estimator_status"] for r in records
    ])

    modes = np.array([
        r["mode"] for r in records
    ])

    usable = np.isin(
        statuses,
        ["TRACKING", "PREDICTING"]
    )

    print("\nESTIMATOR AVAILABILITY")
    print("-" * 55)

    print(f"Total camera frames: {len(records)}")

    for status in EstimatorStatus:

        count = np.count_nonzero(
            statuses == status.value
        )

        print(f"{status.value}: {count}")

    print(
        f"Raw pose availability: "
        f"{np.mean(modes == 'FULL_POSE'):.2%}"
    )

    print(
        f"Estimator tracking/predicting availability: "
        f"{np.mean(usable):.2%}"
    )

    print(
        f"Accepted measurements: "
        f"{estimator.accepted_measurements}"
    )

    print(
        f"Rejected measurements: "
        f"{estimator.rejected_measurements}"
    )

    print("\nMATCHED-FRAME ACCURACY")
    print("-" * 55)

    for variable in VARIABLES:

        actual = np.array([
            r[f"true_{variable}"]
            for r in records
        ])

        raw = np.array([
            r[f"estimated_{variable}"]
            for r in records
        ])

        filtered = np.array([
            r[f"filtered_{variable}"]
            for r in records
        ])

        raw_error = calculate_errors(
            actual, raw, variable
        )

        filtered_error = calculate_errors(
            actual, filtered, variable
        )

        # Compare both methods on identical frames.

        matched = (
            np.isfinite(raw_error)
            & np.isfinite(filtered_error)
            & usable
        )

        raw_rmse = rmse(raw_error[matched])

        filtered_rmse = rmse(
            filtered_error[matched]
        )

        improvement = np.nan

        if np.isfinite(raw_rmse) and raw_rmse > 0:

            improvement = 100 * (
                1 - filtered_rmse / raw_rmse
            )

        unit = "deg" if variable == "yaw" else "m"

        print(f"\n{variable.upper()}")

        print(
            f"  Matched frames: "
            f"{np.count_nonzero(matched)}"
        )

        print(
            f"  Raw RMSE: "
            f"{raw_rmse:.4f} {unit}"
        )

        print(
            f"  Filtered RMSE: "
            f"{filtered_rmse:.4f} {unit}"
        )

        print(
            f"  Improvement: "
            f"{improvement:.2f}%"
        )

        # Evaluate predictions when vision is unavailable.

        missing = (
            (modes != "FULL_POSE")
            & (statuses == "PREDICTING")
            & np.isfinite(filtered_error)
        )

        print(
            f"  Prediction-only frames: "
            f"{np.count_nonzero(missing)}"
        )

        if np.any(missing):

            print(
                f"  Prediction RMSE: "
                f"{rmse(filtered_error[missing]):.4f} "
                f"{unit}"
            )

            print(
                f"  Maximum prediction error: "
                f"{np.max(np.abs(filtered_error[missing])):.4f} "
                f"{unit}"
            )

    print("\nPROCESSING PERFORMANCE")
    print("-" * 55)

    for key in [
        "render_ms",
        "perception_ms",
        "estimation_ms",
        "total_ms"
    ]:

        values = np.array([
            r[key] for r in records
        ])

        print(f"\n{key}")

        print(
            f"  Mean: {np.mean(values):.3f} ms"
        )

        print(
            f"  P95: "
            f"{np.percentile(values, 95):.3f} ms"
        )

    total = np.array([
        r["total_ms"] for r in records
    ])

    print(
        f"\nFrames within 100 ms budget: "
        f"{np.mean(total <= 100):.2%}"
    )


# -----------------------------------------
# Visualization
# -----------------------------------------

def plot_estimation(
    records,
    output_path,
    prediction_limit,
    show=True
):

    t = np.array([
        r["time"] for r in records
    ])

    statuses = np.array([
        r["estimator_status"] for r in records
    ])

    modes = np.array([
        r["mode"] for r in records
    ])

    fig, axes = plt.subplots(
        4, 3,
        figsize=(19, 15)
    )

    for i, variable in enumerate(VARIABLES):

        actual = np.array([
            r[f"true_{variable}"]
            for r in records
        ])

        raw = np.array([
            r[f"estimated_{variable}"]
            for r in records
        ])

        filtered = np.array([
            r[f"filtered_{variable}"]
            for r in records
        ])

        # Do not display unreliable estimates
        # as valid navigation outputs.

        filtered[statuses == "UNRELIABLE"] = np.nan

        unit = "deg" if variable == "yaw" else "m"

        ax = axes.flat[i]

        ax.plot(
            t, actual,
            label="Ground truth"
        )

        ax.plot(
            t, raw,
            ".",
            alpha=0.6,
            label="Raw vision"
        )

        ax.plot(
            t, filtered,
            "--",
            label="Filtered estimate"
        )

        ax.set_title(
            f"{variable.replace('_', ' ').title()} ({unit})"
        )

        ax.legend()
        ax.grid(alpha=0.3)

        # Corresponding estimation error plot.

        ax = axes.flat[i + 4]

        ax.plot(
            t,
            calculate_errors(actual, raw, variable),
            alpha=0.6,
            label="Raw error"
        )

        ax.plot(
            t,
            calculate_errors(actual, filtered, variable),
            label="Filtered error"
        )

        ax.axhline(
            0,
            linestyle="--",
            color="black",
            alpha=0.5
        )

        ax.set_title(
            f"{variable.replace('_', ' ').title()} error ({unit})"
        )

        ax.legend()
        ax.grid(alpha=0.3)

    # Perception availability.

    mode_mapping = {
        "LOST": 0,
        "GEOMETRY_ONLY": 1,
        "FULL_POSE": 2
    }

    ax = axes.flat[8]

    ax.step(
        t,
        [mode_mapping[m] for m in modes],
        where="post"
    )

    ax.set_yticks(
        [0, 1, 2],
        ["LOST", "GEOMETRY", "FULL POSE"]
    )

    ax.set_title("Perception status")
    ax.grid(alpha=0.3)

    # Estimator availability.

    status_mapping = {
        "UNINITIALIZED": 0,
        "UNRELIABLE": 1,
        "PREDICTING": 2,
        "TRACKING": 3
    }

    ax = axes.flat[9]

    ax.step(
        t,
        [status_mapping[s] for s in statuses],
        where="post"
    )

    ax.set_yticks(
        [0, 1, 2, 3],
        [
            "UNINITIALIZED",
            "UNRELIABLE",
            "PREDICTING",
            "TRACKING"
        ]
    )

    ax.set_title("Estimator status")
    ax.grid(alpha=0.3)

    # Time since last accepted visual pose.

    ax = axes.flat[10]

    ax.plot(
        t,
        [r["time_since_update"] for r in records]
    )

    ax.axhline(
        prediction_limit,
        color="red",
        linestyle="--",
        label="Prediction limit"
    )

    ax.set_title("Visual measurement age")
    ax.set_ylabel("Seconds")
    ax.legend()
    ax.grid(alpha=0.3)

    # Processing latency.

    ax = axes.flat[11]

    for key, label in [
        ("render_ms", "Rendering"),
        ("perception_ms", "Perception"),
        ("estimation_ms", "Estimation"),
        ("total_ms", "Total")
    ]:

        ax.plot(
            t,
            [r[key] for r in records],
            label=label
        )

    ax.axhline(
        100,
        color="red",
        linestyle="--",
        label="10 Hz budget"
    )

    ax.set_title("Processing latency")
    ax.set_ylabel("Milliseconds")
    ax.legend()
    ax.grid(alpha=0.3)

    for ax in axes.flat:
        ax.set_xlabel("Simulation time (s)")

    fig.suptitle(
        "Dynamic Perception and State Estimation",
        fontsize=18
    )

    fig.tight_layout()

    fig.savefig(output_path, dpi=150)

    if show:
        plt.show()

    plt.close(fig)


# -----------------------------------------
# Main evaluation
# -----------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--scenario",
        choices=SCENARIOS.keys(),
        default="centered"
    )

    parser.add_argument(
        "--no-display",
        action="store_true"
    )

    args = parser.parse_args()

    dt = 0.05
    camera_fps = 10

    frame_stride = round(
        1 / (dt * camera_fps)
    )

    # Generate baseline trajectory.

    history, final_state, status, duration = simulate(
        args.scenario,
        dt=dt
    )

    print(f"Scenario: {args.scenario}")
    print(f"Guidance status: {status}")
    print(f"Simulation duration: {duration:.2f} s")

    # Initialize existing modules.

    renderer = OnboardRunwayRenderer()

    camera = OnboardCamera(renderer)

    K = renderer.renderer.camera.K

    perception = HybridPerception(
        camera_matrix=K,
        config=PerceptionConfig(
            runway_length=150.0,
            runway_width=15.0
        )
    )

    estimator = StateEstimator()

    output_dir = (
        Path("results")
        / "dynamic_estimation"
        / args.scenario
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    records = []

    accumulated_estimation_ms = 0.0

    for i, row in enumerate(history):

        # 1. Predict at simulation frequency (20 Hz).

        if i > 0:

            previous = history[i - 1]

            motion = create_motion_measurement(
                previous, row
            )

            actual_dt = (
                row["time"] - previous["time"]
            )

            start = time.perf_counter()

            estimator.predict(
                motion,
                actual_dt
            )

            accumulated_estimation_ms += (
                time.perf_counter() - start
            ) * 1000

        # Camera updates occur at 10 Hz.

        if i % frame_stride != 0:
            continue

        # 2. Render camera image.

        state = reconstruct_state(row)

        start = time.perf_counter()

        image = camera.capture(state)

        render_ms = (
            time.perf_counter() - start
        ) * 1000

        # 3. Process image independently.

        start = time.perf_counter()

        result, debug = perception.process(image)

        perception_ms = (
            time.perf_counter() - start
        ) * 1000

        # 4. Apply visual measurement correction.

        start = time.perf_counter()

        measurement = perception_to_measurement(
            result
        )

        accepted = None

        if measurement is not None:

            accepted = estimator.correct(
                measurement
            )

        estimation_ms = (
            accumulated_estimation_ms
            + (time.perf_counter() - start) * 1000
        )

        accumulated_estimation_ms = 0.0

        # 5. Record ground truth for evaluation only.

        record = create_record(
            row,
            result,
            debug,
            render_ms,
            perception_ms
        )

        record = add_estimator_record(
            record,
            estimator,
            accepted,
            estimation_ms
        )

        records.append(record)

        print(
            f"t={row['time']:5.2f} s | "
            f"d={row['distance']:6.1f} m | "
            f"{result.mode.value:14s} | "
            f"{estimator.status.value:13s} | "
            f"age={estimator.time_since_update:.2f} s"
        )

    if not records:
        raise RuntimeError("No frames processed")

    save_records(
        records,
        output_dir / "measurements.csv"
    )

    print_estimation_metrics(
        records,
        estimator
    )

    plot_estimation(
        records,
        output_dir / "evaluation.png",
        estimator.config.max_prediction_time,
        show=not args.no_display
    )

    print(f"\nResults saved in: {output_dir}")


if __name__ == "__main__":
    main()
