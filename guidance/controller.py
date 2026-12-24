import math
from dataclasses import dataclass

import numpy as np

from dynamics.fixed_wing import AircraftCommand


@dataclass
class GuidanceMeasurement:
    distance_m: float
    cross_track_m: float
    altitude_m: float
    yaw_deg: float


@dataclass
class GuidanceConfig:
    lookahead_m: float = 40.0
    heading_gain: float = 1.5
    max_bank_deg: float = 25.0

    glide_angle_deg: float = 5.0
    threshold_height_m: float = 2.0
    altitude_gain: float = 0.8

    min_gamma_deg: float = -10.0
    max_gamma_deg: float = 5.0

    approach_speed_mps: float = 15.0


def wrap_angle_deg(angle):
    """Wrap an angle into [-180, 180)."""
    return (angle + 180.0) % 360.0 - 180.0


class ApproachController:

    def __init__(self, config=None):
        self.config = (
            config if config is not None
            else GuidanceConfig()
        )

        self.validate_config()

    def validate_config(self):
        c = self.config

        if not np.isfinite(list(vars(c).values())).all():
            raise ValueError("Non-finite configuration")

        if c.lookahead_m <= 0:
            raise ValueError("Lookahead must be positive")

        if c.heading_gain <= 0:
            raise ValueError("Heading gain must be positive")

        if not 0 < c.max_bank_deg < 90:
            raise ValueError("Invalid bank limit")

        if not 0 < c.glide_angle_deg < 90:
            raise ValueError("Invalid glide angle")

        if c.threshold_height_m < 0:
            raise ValueError("Invalid threshold height")

        if c.altitude_gain <= 0:
            raise ValueError("Altitude gain must be positive")

        if not -90 < c.min_gamma_deg < 0:
            raise ValueError("Invalid descent limit")

        if not 0 <= c.max_gamma_deg < 90:
            raise ValueError("Invalid climb limit")

        if c.approach_speed_mps <= 0:
            raise ValueError("Invalid approach speed")

    def lateral_guidance(self, measurement):
        c = self.config

        desired_heading_deg = math.degrees(
            math.atan2(
                -measurement.cross_track_m,
                c.lookahead_m
            )
        )

        heading_error_deg = wrap_angle_deg(
            desired_heading_deg - measurement.yaw_deg
        )

        raw_bank_deg = (
            c.heading_gain * heading_error_deg
        )

        bank_command_deg = float(np.clip(
            raw_bank_deg,
            -c.max_bank_deg,
            c.max_bank_deg
        ))

        debug = {
            "desired_heading_deg": desired_heading_deg,
            "heading_error_deg": heading_error_deg,
            "raw_bank_deg": raw_bank_deg,
            "bank_command_deg": bank_command_deg
        }

        return bank_command_deg, debug

    def vertical_guidance(self, measurement):
        c = self.config

        beta = math.radians(c.glide_angle_deg)
        yaw = math.radians(measurement.yaw_deg)

        desired_altitude_m = (
            c.threshold_height_m
            + measurement.distance_m * math.tan(beta)
        )

        altitude_error_m = (
            measurement.altitude_m - desired_altitude_m
        )

        gamma_feedforward_deg = math.degrees(
            -math.atan(
                math.cos(yaw) * math.tan(beta)
            )
        )

        raw_gamma_deg = (
            gamma_feedforward_deg
            - c.altitude_gain * altitude_error_m
        )

        gamma_command_deg = float(np.clip(
            raw_gamma_deg,
            c.min_gamma_deg,
            c.max_gamma_deg
        ))

        debug = {
            "desired_altitude_m": desired_altitude_m,
            "altitude_error_m": altitude_error_m,
            "gamma_feedforward_deg": gamma_feedforward_deg,
            "raw_gamma_deg": raw_gamma_deg,
            "gamma_command_deg": gamma_command_deg
        }

        return gamma_command_deg, debug

    def compute_command(self, measurement):

        values = [
            measurement.distance_m,
            measurement.cross_track_m,
            measurement.altitude_m,
            measurement.yaw_deg
        ]

        if not np.isfinite(values).all():
            raise ValueError("Invalid guidance measurement")

        if measurement.distance_m < 0:
            raise ValueError("Aircraft has passed threshold")

        if measurement.altitude_m < 0:
            raise ValueError("Aircraft is below ground")

        roll_deg, lateral_debug = (
            self.lateral_guidance(measurement)
        )

        gamma_deg, vertical_debug = (
            self.vertical_guidance(measurement)
        )

        command = AircraftCommand(
            airspeed_mps=self.config.approach_speed_mps,
            roll_deg=roll_deg,
            gamma_deg=gamma_deg
        )

        debug = {
            **lateral_debug,
            **vertical_debug
        }

        return command, debug