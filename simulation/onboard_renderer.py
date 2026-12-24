import numpy as np

from simulation.camera_renderer import (
    RunwayCameraRenderer
)


class OnboardRunwayRenderer:

    def __init__(self, renderer=None):

        self.renderer = (
            renderer
            if renderer is not None
            else RunwayCameraRenderer()
        )

    def __call__(self, pose):

        position = np.array([
            -pose.distance_m,
            pose.cross_track_m,
            -pose.altitude_m
        ], dtype=np.float64)

        image, ground_truth, H = (
            self.renderer.render(
                position=position,
                roll_deg=pose.roll_deg,
                pitch_deg=pose.pitch_deg,
                yaw_deg=pose.yaw_deg
            )
        )

        return image