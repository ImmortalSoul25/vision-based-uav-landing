from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class CameraPose:
    distance_m: float
    cross_track_m: float
    altitude_m: float

    roll_deg: float
    pitch_deg: float
    yaw_deg: float


def aircraft_to_camera_pose(
    state,
    alpha_deg=3.0
):
    """
    Convert an AircraftState into a camera pose.

    Assumptions:
    - Camera is located at aircraft reference point.
    - Camera is aligned with aircraft body.
    - Angle of attack is constant.
    """

    pose = CameraPose(
        distance_m=float(state.distance_m),
        cross_track_m=float(state.cross_track_m),
        altitude_m=float(state.altitude_m),

        roll_deg=math.degrees(state.roll_rad),

        pitch_deg=(
            math.degrees(state.gamma_rad)
            + alpha_deg
        ),

        yaw_deg=math.degrees(state.yaw_rad)
    )

    values = [
        pose.distance_m,
        pose.cross_track_m,
        pose.altitude_m,
        pose.roll_deg,
        pose.pitch_deg,
        pose.yaw_deg
    ]

    if not np.isfinite(values).all():
        raise ValueError("Camera pose must be finite")

    if pose.altitude_m <= 0:
        raise ValueError(
            "Camera must be above the ground"
        )

    return pose


class OnboardCamera:
    """
    Connect aircraft dynamics to a physical
    runway image renderer.
    """

    def __init__(
        self,
        renderer,
        alpha_deg=3.0
    ):
        if not callable(renderer):
            raise TypeError(
                "Renderer must be callable"
            )

        self.renderer = renderer
        self.alpha_deg = alpha_deg

    def capture(self, state):
        pose = aircraft_to_camera_pose(
            state,
            alpha_deg=self.alpha_deg
        )

        image = self.renderer(pose)

        if not isinstance(image, np.ndarray):
            raise TypeError(
                "Renderer must return a NumPy image"
            )

        if (
            image.ndim != 3
            or image.shape[2] != 3
            or image.size == 0
            or image.dtype != np.uint8
        ):
            raise ValueError(
                "Expected a non-empty uint8 BGR image"
            )

        return image