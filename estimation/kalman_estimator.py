"""Diagonal Kalman filter for measured ground velocity and direct visual poses."""

from dataclasses import dataclass
import math

import numpy as np
from estimation.range_calibration import distance_std

from estimation.state_estimator import (
    EstimatorConfig, EstimatorStatus, MotionMeasurement, NavigationState, StateEstimator, wrap_angle,
)


@dataclass(frozen=True)
class KalmanConfig:
    """Trial standard deviations in state order (m, m, m, rad). Motion per sqrt(s)."""

    pose_std: tuple = (1.5, 0.25, 0.25, math.radians(0.5))
    motion_std: tuple = (0.45, 0.25, 0.18, math.radians(0.45))
    max_std: tuple = (3.0, 1.0, 0.75, math.radians(3))
    nis_limit: float = 13.28
    confirm_after_s: float = 0.4
    confirmation_window_s: float = 0.16
    range_noise: bool = False

    def __post_init__(self):
        for values in (self.pose_std, self.motion_std, self.max_std):
            if len(values) != 4 or not all(0 < v < math.inf for v in values):
                raise ValueError("Expected four finite positive standard deviations")
        if not all(0 < v < math.inf for v in (
            self.nis_limit, self.confirm_after_s, self.confirmation_window_s,
        )):
            raise ValueError("Invalid gate or timing")


class KalmanEstimator(StateEstimator):
    """Independent state variances with a joint normalized innovation gate."""

    def __init__(self, settings: KalmanConfig, config: EstimatorConfig | None = None):
        self.settings = settings
        self.q = np.square(settings.motion_std)
        self.r = np.square(settings.pose_std)
        super().__init__(config)

    def reset(self):
        super().reset()
        self.variance = self.r.copy()
        self.nis = None
        self.gain = None
        self.pending = None

    def initialize(self, measurement: NavigationState):
        state = super().initialize(measurement)
        self.variance = self.r.copy()
        self.pending = self.nis = self.gain = None
        return state

    def _check_limits(self):
        if np.any(self.variance > np.square(self.settings.max_std)):
            self.status = EstimatorStatus.UNRELIABLE

    def predict(self, motion: MotionMeasurement, dt: float, *, ground_velocity=None):
        if ground_velocity is None:
            raise ValueError("Kalman prediction requires measured ground velocity")
        if self.status is EstimatorStatus.UNRELIABLE:
            return None
        state = super().predict(motion, dt, ground_velocity=ground_velocity)
        if state is not None:
            self.variance += self.q * dt
            self.nis = self.gain = None
            self._check_limits()
        return state

    def _reject(self, reason: str) -> bool:
        self.last_rejection_reason = reason
        self.rejected_measurements += 1
        self.pending = None
        return False

    def correct(self, measurement: NavigationState, *, age_s: float = 0.0) -> bool:
        if not math.isfinite(age_s) or age_s < 0:
            raise ValueError("Invalid pose age")
        self.nis = self.gain = None
        if not self.valid_pose(measurement):
            return self._reject("Invalid pose")
        if self.status is EstimatorStatus.UNRELIABLE or age_s > self.config.max_prediction_time:
            return self._reject("Expired or unreliable estimate")
        if self.initialized and age_s > self.time_since_update + 1e-12:
            return self._reject("Out-of-order pose")
        noise = self.r + age_s * self.q
        if self.settings.range_noise:
            # Rounded training RMSE at the centres of the three distance bins.
            sigma = distance_std(measurement.distance)
            noise[0] = sigma ** 2 + age_s * self.q[0]
        if not self.initialized:
            self.initialize(measurement)
            self.variance = noise
        else:
            residual = measurement.as_array() - self._state
            residual[3] = wrap_angle(residual[3])
            self.last_innovation = residual
            total = self.variance + noise
            self.nis = float(np.sum(residual ** 2 / total))
            if self.nis > self.settings.nis_limit:
                return self._reject("Normalized innovation gate")
            if self.time_since_update - age_s >= self.settings.confirm_after_s - 1e-12:
                # Residuals share the same predicted trajectory until a correction is accepted.
                elapsed = self.time_since_update - age_s
                if self.pending is None or elapsed - self.pending[0] > self.settings.confirmation_window_s:
                    self.pending = (elapsed, residual, noise)
                    self.last_rejection_reason = "Awaiting confirmation"
                    return False
                previous, prior, prior_noise = self.pending
                delta = residual - prior
                delta[3] = wrap_angle(delta[3])
                if elapsed <= previous or np.sum(delta ** 2 / (noise + prior_noise)) > self.settings.nis_limit:
                    return self._reject("Inconsistent confirmation")
            self.gain = self.variance / total
            self._state += self.gain * residual
            self._state[3] = wrap_angle(self._state[3])
            self.variance = self.variance * noise / total
            self.accepted_measurements += 1
        self.pending = None
        self.last_rejection_reason = None
        self.time_since_update = age_s
        self.status = EstimatorStatus.TRACKING
        self._check_limits()
        return True

    def step(self, motion, dt, measurement=None, *, ground_velocity, age_s=0.0):
        self.predict(motion, dt, ground_velocity=ground_velocity)
        if measurement is not None:
            self.correct(measurement, age_s=age_s)
        return self.state
