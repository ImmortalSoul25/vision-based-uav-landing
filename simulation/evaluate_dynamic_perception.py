import argparse
import csv
import math
import time
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt

from dynamics.aircraft_state import AircraftState

from guidance.test_guidance import (
    simulate,
    SCENARIOS
)

from camera.onboard_camera import OnboardCamera

from simulation.onboard_renderer import (
    OnboardRunwayRenderer
)

from perception.hybrid_perception import (
    HybridPerception,
    PerceptionConfig
)

from simulation.perception_metrics import (
    calculate_error_metrics,
    calculate_angular_error,
    calculate_availability
)


def reconstruct_state(row):

    return AircraftState(
        distance_m=row["distance"],
        cross_track_m=row["cross_track"],
        altitude_m=row["altitude"],
        airspeed_mps=row["airspeed"],
        roll_rad=math.radians(row["roll"]),
        gamma_rad=math.radians(row["gamma"]),
        yaw_rad=math.radians(row["yaw"])
    )


def create_record(
    row,
    result,
    debug,
    render_ms,
    perception_ms
):

    record = {
        "time": row["time"],

        "mode": result.mode.value,

        "true_distance": row["distance"],
        "true_cross_track": row["cross_track"],
        "true_altitude": row["altitude"],
        "true_yaw": row["yaw"],

        "estimated_distance": np.nan,
        "estimated_cross_track": np.nan,
        "estimated_altitude": np.nan,
        "estimated_yaw": np.nan,

        "reprojection_rmse": np.nan,

        "render_ms": render_ms,
        "perception_ms": perception_ms,

        "total_ms": render_ms + perception_ms,

        "pose_status": debug["pose_status"],
        "geometry_status": debug["geometry_status"]
    }

    if result.has_pose:

        pose = result.pose

        record.update({
            "estimated_distance":
                pose["distance_to_threshold_m"],

            "estimated_cross_track":
                pose["cross_track_error_m"],

            "estimated_altitude":
                pose["altitude_m"],

            "estimated_yaw":
                pose["yaw_deg"],

            "reprojection_rmse":
                pose["reprojection_rmse_px"]
        })

    return record


def draw_overlay(image, result, record):

    display = image.copy()

    colors = {
        "FULL_POSE": (0, 255, 0),
        "GEOMETRY_ONLY": (0, 165, 255),
        "LOST": (0, 0, 255)
    }

    color = colors[record["mode"]]

    # Draw detected runway corners.

    if result.corners is not None:

        corners = np.rint(
            result.corners
        ).astype(np.int32)

        cv2.polylines(
            display,
            [corners],
            True,
            color,
            2
        )

        for point in corners:

            cv2.circle(
                display,
                tuple(point),
                5,
                color,
                -1
            )

    # Display true and estimated values.

    labels = [
        f"Mode: {record['mode']}",

        f"Time: {record['time']:.1f} s",

        f"True distance: "
        f"{record['true_distance']:.2f} m",

        f"True cross-track: "
        f"{record['true_cross_track']:.2f} m",

        f"True altitude: "
        f"{record['true_altitude']:.2f} m"
    ]

    if result.has_pose:

        labels.extend([
            f"Est. distance: "
            f"{record['estimated_distance']:.2f} m",

            f"Est. cross-track: "
            f"{record['estimated_cross_track']:.2f} m",

            f"Est. altitude: "
            f"{record['estimated_altitude']:.2f} m",

            f"Est. yaw: "
            f"{record['estimated_yaw']:.2f} deg"
        ])

    labels.append(
        f"Processing: {record['total_ms']:.1f} ms"
    )

    panel_height = 20 + len(labels) * 27

    cv2.rectangle(
        display,
        (5, 5),
        (410, panel_height),
        (25, 25, 25),
        -1
    )

    for i, label in enumerate(labels):

        cv2.putText(
            display,
            label,
            (15, 30 + i * 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color if i == 0 else (255, 255, 255),
            1,
            cv2.LINE_AA
        )

    return display


def save_records(records, output_path):

    with open(
        output_path,
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(records[0].keys())
        )

        writer.writeheader()
        writer.writerows(records)


def print_metrics(records):

    availability = calculate_availability(
        records
    )

    print("\nPERCEPTION AVAILABILITY")
    print("-" * 50)

    print(f"Total frames: {availability['total']}")

    for mode in [
        "FULL_POSE",
        "GEOMETRY_ONLY",
        "LOST"
    ]:

        print(f"{mode}: {availability[mode]}")

    print(
        f"Pose availability: "
        f"{availability['pose_availability']:.2%}"
    )

    print(
        f"Detection availability: "
        f"{availability['detection_availability']:.2%}"
    )

    print("\nPOSE ESTIMATION ACCURACY")
    print("-" * 50)

    for variable in [
        "distance",
        "cross_track",
        "altitude",
        "yaw"
    ]:

        actual = np.array([
            r[f"true_{variable}"]
            for r in records
        ])

        estimated = np.array([
            r[f"estimated_{variable}"]
            for r in records
        ])

        if variable == "yaw":

            error = calculate_angular_error(
                actual, estimated
            )

            metrics = calculate_error_metrics(
                np.zeros_like(error),
                error
            )

        else:

            metrics = calculate_error_metrics(
                actual, estimated
            )

        print(f"\n{variable.upper()}")

        if metrics is None:

            print("No valid estimates")
            continue

        for key, value in metrics.items():

            if key == "count":
                print(f"  {key}: {value}")
            else:
                print(f"  {key}: {value:.4f}")

    print("\nPROCESSING PERFORMANCE")
    print("-" * 50)

    for key in [
        "render_ms",
        "perception_ms",
        "total_ms"
    ]:

        values = np.array([
            r[key] for r in records
        ])

        print(f"\n{key}")

        print(
            f"  Mean: {np.mean(values):.2f} ms"
        )

        print(
            f"  P95: "
            f"{np.percentile(values, 95):.2f} ms"
        )

    total_times = np.array([
        r["total_ms"] for r in records
    ])

    print(
        f"\nProcessing throughput: "
        f"{1000 / np.mean(total_times):.2f} FPS"
    )

    print(
        f"Frames within 100 ms budget: "
        f"{np.mean(total_times <= 100):.2%}"
    )


def plot_evaluation(records, output_path):

    t = np.array([
        r["time"] for r in records
    ])

    fig, axes = plt.subplots(
        3, 3,
        figsize=(17, 12)
    )

    variables = [
        ("distance", "Distance (m)"),
        ("cross_track", "Cross-track (m)"),
        ("altitude", "Altitude (m)"),
        ("yaw", "Yaw (deg)")
    ]

    for i, (variable, label) in enumerate(
        variables
    ):

        actual = np.array([
            r[f"true_{variable}"]
            for r in records
        ])

        estimated = np.array([
            r[f"estimated_{variable}"]
            for r in records
        ])

        ax = axes.flat[i]

        ax.plot(
            t, actual,
            label="Ground truth"
        )

        ax.plot(
            t, estimated,
            "--",
            label="Estimated"
        )

        ax.set_title(label)
        ax.set_xlabel("Time (s)")
        ax.legend()
        ax.grid(alpha=0.3)

    # Cross-track estimation error

    cross_track_error = np.array([
        r["estimated_cross_track"]
        - r["true_cross_track"]
        for r in records
    ])

    ax = axes.flat[4]

    ax.plot(t, cross_track_error)
    ax.axhline(0, linestyle="--")
    ax.set_title("Cross-track estimation error")
    ax.set_ylabel("Error (m)")
    ax.set_xlabel("Time (s)")
    ax.grid(alpha=0.3)

    # Altitude estimation error

    altitude_error = np.array([
        r["estimated_altitude"]
        - r["true_altitude"]
        for r in records
    ])

    ax = axes.flat[5]

    ax.plot(t, altitude_error)
    ax.axhline(0, linestyle="--")
    ax.set_title("Altitude estimation error")
    ax.set_ylabel("Error (m)")
    ax.set_xlabel("Time (s)")
    ax.grid(alpha=0.3)

    # Perception mode

    mode_mapping = {
        "LOST": 0,
        "GEOMETRY_ONLY": 1,
        "FULL_POSE": 2
    }

    modes = [
        mode_mapping[r["mode"]]
        for r in records
    ]

    ax = axes.flat[6]

    ax.step(t, modes, where="post")

    ax.set_yticks(
        [0, 1, 2],
        ["LOST", "GEOMETRY", "FULL POSE"]
    )

    ax.set_title("Perception availability")
    ax.set_xlabel("Time (s)")
    ax.grid(alpha=0.3)

    # Processing latency

    ax = axes.flat[7]

    for key, label in [
        ("render_ms", "Rendering"),
        ("perception_ms", "Perception"),
        ("total_ms", "Total")
    ]:

        ax.plot(
            t,
            [r[key] for r in records],
            label=label
        )

    ax.axhline(
        100,
        linestyle="--",
        color="red",
        label="10 Hz budget"
    )

    ax.set_title("Processing latency")
    ax.set_ylabel("Time (ms)")
    ax.set_xlabel("Simulation time (s)")
    ax.legend()
    ax.grid(alpha=0.3)

    # Reprojection error

    ax = axes.flat[8]

    ax.plot(
        t,
        [
            r["reprojection_rmse"]
            for r in records
        ]
    )

    ax.set_title("Reprojection RMSE")
    ax.set_ylabel("Error (pixels)")
    ax.set_xlabel("Time (s)")
    ax.grid(alpha=0.3)

    fig.suptitle(
        "Dynamic Perception Evaluation",
        fontsize=17
    )

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=150
    )

    plt.show()
    plt.close(fig)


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

    # Generate the baseline aircraft trajectory.

    history, final_state, status, duration = (
        simulate(
            args.scenario,
            dt=dt
        )
    )

    print(f"Guidance status: {status}")
    print(f"Simulation duration: {duration:.2f} s")

    # Initialize camera and renderer.

    renderer = OnboardRunwayRenderer()

    camera = OnboardCamera(renderer)

    # Use the SAME calibration as the renderer.

    K = renderer.renderer.camera.K

    perception = HybridPerception(
        camera_matrix=K,
        config=PerceptionConfig(
            runway_length=150.0,
            runway_width=15.0
        )
    )

    output_dir = (
        Path("results")
        / "dynamic_perception"
        / args.scenario
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    first_image = camera.capture(
        reconstruct_state(history[0])
    )

    height, width = first_image.shape[:2]

    writer = cv2.VideoWriter(
        str(output_dir / "approach.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        camera_fps,
        (width, height)
    )

    if not writer.isOpened():

        raise RuntimeError(
            "Could not initialize video writer"
        )

    records = []

    sampled_history = history[::frame_stride]

    try:

        for i, row in enumerate(
            sampled_history
        ):

            state = reconstruct_state(row)

            # 1. Generate raw camera image.

            start = time.perf_counter()

            image = camera.capture(state)

            render_ms = (
                time.perf_counter() - start
            ) * 1000

            # 2. Independent vision processing.

            start = time.perf_counter()

            result, debug = perception.process(
                image
            )

            perception_ms = (
                time.perf_counter() - start
            ) * 1000

            # 3. Record evaluation information.

            record = create_record(
                row,
                result,
                debug,
                render_ms,
                perception_ms
            )

            records.append(record)

            # 4. Annotate a separate image.

            display = draw_overlay(
                image,
                result,
                record
            )

            writer.write(display)

            print(
                f"Frame {i + 1:03d}/"
                f"{len(sampled_history):03d} | "
                f"d={state.distance_m:6.1f} m | "
                f"{result.mode.value:14s} | "
                f"{record['total_ms']:6.1f} ms"
            )

            if not args.no_display:

                cv2.imshow(
                    "Dynamic perception",
                    display
                )

                key = cv2.waitKey(1) & 0xFF

                if key in (27, ord("q")):
                    break

    finally:

        writer.release()
        cv2.destroyAllWindows()

    if not records:
        raise RuntimeError("No frames processed")

    save_records(
        records,
        output_dir / "measurements.csv"
    )

    print_metrics(records)

    plot_evaluation(
        records,
        output_dir / "evaluation.png"
    )

    print(f"\nResults saved in: {output_dir}")


if __name__ == "__main__":
    main()