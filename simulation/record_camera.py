import math
import time
from pathlib import Path

import cv2
import numpy as np

from dynamics.fixed_wing import AircraftState
from camera.onboard_camera import OnboardCamera
from simulation.onboard_renderer import (
    OnboardRunwayRenderer
)


def prescribed_state(t):

    distance = 150.0 - 15.0 * t

    cross_track = (
        10.0 * math.exp(-0.5 * t)
    )

    altitude = (
        2.0
        + distance * math.tan(math.radians(5))
    )

    return AircraftState(
        distance_m=distance,
        cross_track_m=cross_track,
        altitude_m=altitude,
        airspeed_mps=15.0,
        roll_rad=0.0,
        gamma_rad=math.radians(-5),
        yaw_rad=0.0
    )


def main():

    fps = 10
    duration = 9.5

    camera = OnboardCamera(
        OnboardRunwayRenderer()
    )

    output_dir = Path("results/onboard_camera")

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    first_frame = camera.capture(
        prescribed_state(0)
    )

    height, width = first_frame.shape[:2]

    video_path = output_dir / "approach.mp4"

    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    if not writer.isOpened():
        raise RuntimeError(
            "Could not open video writer"
        )

    render_times = []

    frame_count = int(duration * fps)

    try:

        for i in range(frame_count):

            t = i / fps

            state = prescribed_state(t)

            start = time.perf_counter()

            image = camera.capture(state)

            elapsed_ms = (
                time.perf_counter() - start
            ) * 1000

            render_times.append(elapsed_ms)

            # Draw information only on a copy.
            display = image.copy()

            labels = [
                f"Time: {t:.1f} s",
                f"Distance: {state.distance_m:.2f} m",
                f"Cross-track: {state.cross_track_m:.2f} m",
                f"Altitude: {state.altitude_m:.2f} m"
            ]

            for j, label in enumerate(labels):

                cv2.putText(
                    display,
                    label,
                    (20, 35 + j * 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 0),
                    4,
                    cv2.LINE_AA
                )

                cv2.putText(
                    display,
                    label,
                    (20, 35 + j * 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA
                )

            writer.write(display)

            cv2.imshow(
                "Onboard camera",
                display
            )

            key = cv2.waitKey(1) & 0xFF

            if key in (27, ord("q")):
                break

    finally:

        writer.release()
        cv2.destroyAllWindows()

    print("\nCAMERA PERFORMANCE")
    print("-" * 45)

    print(f"Frames: {len(render_times)}")

    print(
        f"Mean render time: "
        f"{np.mean(render_times):.2f} ms"
    )

    print(
        f"95th percentile: "
        f"{np.percentile(render_times, 95):.2f} ms"
    )

    print(
        f"Rendering throughput: "
        f"{1000 / np.mean(render_times):.2f} FPS"
    )

    print(f"Saved: {video_path}")


if __name__ == "__main__":
    main()