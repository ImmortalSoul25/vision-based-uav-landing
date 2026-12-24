from dataclasses import dataclass

import numpy as np


@dataclass
class AircraftState:

    distance_m: float = 60.0
    cross_track_m: float = 0.0
    altitude_m: float = 10.0

    airspeed_mps: float = 15.0

    roll_rad: float = 0.0
    gamma_rad: float = 0.0
    yaw_rad: float = 0.0

    def to_vector(self):

        return np.array([
            self.distance_m,
            self.cross_track_m,
            self.altitude_m,
            self.airspeed_mps,
            self.roll_rad,
            self.gamma_rad,
            self.yaw_rad
        ], dtype=float)

    @classmethod
    def from_vector(cls, vector):

        vector = np.asarray(vector, dtype=float)

        if vector.shape != (7,):
            raise ValueError(
                "Aircraft state must contain 7 values"
            )

        if not np.isfinite(vector).all():
            raise ValueError("Non-finite aircraft state")

        return cls(*vector.tolist())

    @property
    def roll_deg(self):

        return float(np.degrees(self.roll_rad))

    @property
    def gamma_deg(self):

        return float(np.degrees(self.gamma_rad))

    @property
    def yaw_deg(self):

        return float(np.degrees(self.yaw_rad))

    def pitch_deg(self, alpha_deg=3.0):

        return self.gamma_deg + alpha_deg


@dataclass
class AircraftCommand:

    airspeed_mps: float = 15.0
    roll_deg: float = 0.0
    gamma_deg: float = 0.0


@dataclass
class AircraftConfig:

    gravity: float = 9.81

    min_airspeed: float = 10.0
    max_airspeed: float = 25.0

    max_roll_deg: float = 30.0

    min_gamma_deg: float = -12.0
    max_gamma_deg: float = 10.0

    tau_roll: float = 0.5
    tau_gamma: float = 0.8
    tau_speed: float = 1.5

    alpha_deg: float = 3.0