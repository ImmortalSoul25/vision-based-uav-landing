import numpy as np
from dataclasses import dataclass
from enum import Enum


def wrap_angle(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


class EstimatorStatus(str, Enum):
    UNINITIALIZED = "UNINITIALIZED"
    TRACKING = "TRACKING"
    PREDICTING = "PREDICTING"
    UNRELIABLE = "UNRELIABLE"


@dataclass(frozen=True)
class NavigationState:
    distance: float
    cross_track: float
    altitude: float
    yaw: float

    def as_array(self):
        return np.array([
            self.distance,
            self.cross_track,
            self.altitude,
            self.yaw
        ], dtype=float)

    @classmethod
    def from_array(cls, values):
        return cls(
            distance=float(values[0]),
            cross_track=float(values[1]),
            altitude=float(values[2]),
            yaw=float(wrap_angle(values[3]))
        )


@dataclass(frozen=True)
class MotionMeasurement:
    airspeed: float
    gamma: float
    yaw_rate: float


@dataclass
class EstimatorConfig:
    distance_gain: float = 0.25
    cross_track_gain: float = 0.35
    altitude_gain: float = 0.35
    yaw_gain: float = 0.50

    distance_gate: float = 5.0
    cross_track_gate: float = 2.0
    altitude_gate: float = 1.5
    yaw_gate: float = np.deg2rad(5.0)

    max_prediction_time: float = 1.0

    def gains(self):
        return np.array([
            self.distance_gain,
            self.cross_track_gain,
            self.altitude_gain,
            self.yaw_gain
        ])

    def gates(self):
        return np.array([
            self.distance_gate,
            self.cross_track_gate,
            self.altitude_gate,
            self.yaw_gate
        ])


class StateEstimator:

    def __init__(self, config=None):

        self.config = (
            config if config is not None
            else EstimatorConfig()
        )

        self._gains = self.config.gains()
        self._gates = self.config.gates()

        if (
            not np.all(np.isfinite(self._gains))
            or np.any(self._gains < 0)
            or np.any(self._gains > 1)
        ):
            raise ValueError("Gains must be between 0 and 1")

        if (
            not np.all(np.isfinite(self._gates))
            or np.any(self._gates <= 0)
        ):
            raise ValueError("Gates must be positive")

        if (
            not np.isfinite(self.config.max_prediction_time)
            or self.config.max_prediction_time <= 0
        ):
            raise ValueError("Invalid prediction time limit")

        self.reset()

    def reset(self):

        self._state = None

        self.status = EstimatorStatus.UNINITIALIZED

        self.time_since_update = 0.0

        self.accepted_measurements = 0
        self.rejected_measurements = 0

        self.last_innovation = None
        self.last_rejection_reason = None

    @property
    def initialized(self):
        return self._state is not None

    @property
    def state(self):

        if not self.initialized:
            return None

        return NavigationState.from_array(
            self._state
        )

    @staticmethod
    def valid_pose(measurement):

        if not isinstance(measurement, NavigationState):
            return False

        values = measurement.as_array()

        return (
            np.all(np.isfinite(values))
            and measurement.altitude >= 0
        )

    def initialize(self, measurement):

        if not self.valid_pose(measurement):
            raise ValueError("Invalid initial pose")

        self._state = measurement.as_array()

        self._state[3] = wrap_angle(
            self._state[3]
        )

        self.time_since_update = 0.0

        self.status = EstimatorStatus.TRACKING

        self.accepted_measurements += 1

        self.last_innovation = None
        self.last_rejection_reason = None

        return self.state

    def predict(self, motion, dt, *, ground_velocity=None):

        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive")

        motion_values = np.array([
            motion.airspeed,
            motion.gamma,
            motion.yaw_rate
        ])

        if not np.all(np.isfinite(motion_values)):
            raise ValueError("Invalid motion measurement")

        if motion.airspeed < 0:
            raise ValueError("Airspeed cannot be negative")

        if not self.initialized:
            return None

        V = motion.airspeed
        gamma = motion.gamma
        yaw_rate = motion.yaw_rate

        yaw = self._state[3]

        horizontal_speed = V * np.cos(gamma)

        derivatives = np.array([
            -horizontal_speed * np.cos(yaw),
            horizontal_speed * np.sin(yaw),
            V * np.sin(gamma),
            yaw_rate
        ])

        if ground_velocity is not None:
            forward, right = ground_velocity
            if not np.isfinite([forward, right]).all():
                raise ValueError("Nonfinite ground velocity")
            derivatives[:2] = (-forward, right)
        self._state += derivatives * dt

        self._state[3] = wrap_angle(
            self._state[3]
        )

        self.time_since_update += dt

        if (
            self.time_since_update
            > self.config.max_prediction_time + 1e-12
        ):
            self.status = EstimatorStatus.UNRELIABLE
        else:
            self.status = EstimatorStatus.PREDICTING

        return self.state

    def correct(self, measurement):

        if not self.valid_pose(measurement):

            self.rejected_measurements += 1

            self.last_rejection_reason = (
                "Invalid measurement"
            )

            return False

        if not self.initialized:

            self.initialize(measurement)

            return True

        z = measurement.as_array()

        innovation = z - self._state

        innovation[3] = wrap_angle(
            innovation[3]
        )

        self.last_innovation = innovation.copy()

        if np.any(
            np.abs(innovation) > self._gates
        ):

            self.rejected_measurements += 1

            self.last_rejection_reason = (
                "Innovation gate exceeded"
            )

            return False

        self._state += self._gains * innovation

        self._state[3] = wrap_angle(
            self._state[3]
        )

        self.time_since_update = 0.0

        self.status = EstimatorStatus.TRACKING

        self.accepted_measurements += 1

        self.last_rejection_reason = None

        return True

    def step(self, motion, dt, measurement=None):

        self.predict(motion, dt)

        if measurement is not None:
            self.correct(measurement)

        return self.state
