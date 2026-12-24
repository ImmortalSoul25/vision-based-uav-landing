import math
from pathlib import Path

import cv2

from dynamics.fixed_wing import AircraftState
from camera.onboard_camera import OnboardCamera
from simulation.onboard_renderer import (
    OnboardRunwayRenderer
)


def make_state(
    distance=150,
    cross_track=0,
    altitude=15,
    roll=0,
    gamma=-5,
    yaw=0
):

    return AircraftState(
        distance_m=distance,
        cross_track_m=cross_track,
        altitude_m=altitude,
        airspeed_mps=15.0,
        roll_rad=math.radians(roll),
        gamma_rad=math.radians(gamma),
        yaw_rad=math.radians(yaw)
    )


def main():

    camera = OnboardCamera(
        OnboardRunwayRenderer()
    )

    scenarios = {
        "centered": make_state(),

        "closer": make_state(
            distance=60,
            altitude=7
        ),

        "offset_right": make_state(
            cross_track=10
        ),

        "offset_left": make_state(
            cross_track=-10
        ),

        "heading_right": make_state(
            yaw=10
        ),

        "heading_left": make_state(
            yaw=-10
        ),

        "banked_right": make_state(
            roll=15
        ),

        "banked_left": make_state(
            roll=-15
        ),

        "combined": make_state(
            distance=80,
            cross_track=8,
            altitude=10,
            roll=-10,
            yaw=5
        )
    }

    output_dir = (
        Path("results")
        / "onboard_camera"
        / "integration"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    for name, state in scenarios.items():

        image = camera.capture(state)

        output_path = output_dir / f"{name}.png"

        cv2.imwrite(
            str(output_path),
            image
        )

        print(
            f"{name}: "
            f"{image.shape} -> {output_path}"
        )

        cv2.imshow("Onboard camera", image)

        key = cv2.waitKey(0)

        if key == 27:
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()