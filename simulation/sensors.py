"""Seeded, tick-scheduled sensor simulation. SI units except named degree fields."""

from collections import deque
from dataclasses import dataclass
import math

import numpy as np

from dynamics.aircraft_state import AircraftState
from dynamics.wind import WindProfile
from estimation.state_estimator import MotionMeasurement, NavigationState
from guidance.wind_guidance import VelocityMeasurement


@dataclass(frozen=True)
class Channel:
    stride: int = 1
    delay: int = 0
    max_age_s: float = 0.4
    drop_probability: float = 0.0
    outage: tuple[float, float] | None = None

    def __post_init__(self):
        if type(self.stride) is not int or self.stride < 1 or type(self.delay) is not int or self.delay < 0:
            raise ValueError("Expected positive stride and nonnegative delay in ticks")
        if not 0 <= self.drop_probability <= 1 or not 0 < self.max_age_s < math.inf:
            raise ValueError("Invalid dropout probability or maximum age")
        if self.outage is not None:
            start, end = self.outage
            if not 0 <= start < end < math.inf:
                raise ValueError("Invalid outage interval")


@dataclass(frozen=True)
class SensorConfig:
    gps: Channel = Channel()
    air: Channel = Channel()
    attitude: Channel = Channel()
    camera: Channel = Channel()
    position_std_m: float = 0
    velocity_std_mps: float = 0
    air_std_mps: float = 0
    air_bias_mps: float = 0
    gamma_std_deg: float = 0
    rate_std_deg_s: float = 0
    seed: int = 42

    def __post_init__(self):
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("Expected a nonnegative integer seed")
        for value in (self.position_std_m, self.velocity_std_mps, self.air_std_mps,
                      self.gamma_std_deg, self.rate_std_deg_s):
            if not 0 <= value < math.inf:
                raise ValueError("Invalid sensor standard deviation")
        if not math.isfinite(self.air_bias_mps):
            raise ValueError("Invalid airspeed bias")


class SensorUnavailable(ValueError):
    """A required sample is missing, expired or invalid."""


class Stream:
    """Capture on a tick grid, deliver in order and hold until expiry."""

    def __init__(self, config: Channel, seed):
        self.config = config
        self.rng = np.random.default_rng(seed)
        self.pending = deque()
        self.latest = None
        self.tick = -1

    def update(self, now: float, measure, *, hold: bool = True):
        self.tick += 1
        c = self.config
        missing = c.outage is not None and c.outage[0] <= now < c.outage[1]
        if self.tick % c.stride == 0 and not missing and self.rng.random() >= c.drop_probability:
            due = self.tick + (c.delay if self.tick else 0)
            self.pending.append((due, now, measure(self.rng)))
        if not hold:
            self.latest = None
        while self.pending and self.pending[0][0] <= self.tick:
            _, stamp, value = self.pending.popleft()
            self.latest = (stamp, value)
        if self.latest and now - self.latest[0] <= c.max_age_s + 1e-12:
            return self.latest
        return None


class SensorSuite:
    """One continuous mission clock, with independent random streams per sensor."""

    def __init__(self, config: SensorConfig):
        self.config = config
        seeds = np.random.SeedSequence(config.seed).spawn(4)
        self.gps, self.air, self.attitude, self.camera = [
            Stream(channel, seed) for channel, seed in zip(
                (config.gps, config.air, config.attitude, config.camera), seeds
            )
        ]
        self.last_gps_time = None
        self.log = []
        self.displacement = np.zeros(4)

    def gps_fix(self, state: AircraftState, wind: WindProfile, now: float):
        """Return a timestamped runway-frame position and horizontal velocity."""
        def measure(rng):
            speed, track = wind.ground_motion(state, now)
            angle = math.radians(track) if speed else 0
            position = np.array([-state.distance_m, state.cross_track_m, state.altitude_m])
            velocity = np.array([speed * math.cos(angle), speed * math.sin(angle)])
            return (position + rng.normal(0, self.config.position_std_m, 3),
                    velocity + rng.normal(0, self.config.velocity_std_mps, 2))

        if self.last_gps_time != now:
            self.last_gps_time = now
            self.fix = self.gps.update(now, measure)
        return self.fix

    def begin_approach(self):
        # Reacquire vision and motion after a GPS circuit. Keep GPS history.
        for stream in (self.air, self.attitude, self.camera):
            stream.pending.clear()
            stream.latest = None
            stream.tick = -1
        self.displacement.fill(0)

    def observe(self, state, wind, now, pose, dt, gravity):
        c = self.config
        gps = self.gps_fix(state, wind, now)
        air = self.air.update(now, lambda rng: state.airspeed_mps + c.air_bias_mps + rng.normal(0, c.air_std_mps))
        attitude = self.attitude.update(now, lambda rng: (
            state.gamma_rad + math.radians(rng.normal(0, c.gamma_std_deg)),
            gravity * math.tan(state.roll_rad) / state.airspeed_mps
            + math.radians(rng.normal(0, c.rate_std_deg_s)),
        ))
        frame = self.camera.update(now, lambda rng: (pose, self.displacement.copy()), hold=False)
        record = dict(time_s=now, gps_s=gps[0] if gps else None, air_s=air[0] if air else None,
                      attitude_s=attitude[0] if attitude else None, pose_s=None,
                      forward_mps=None, right_mps=None, airspeed_mps=None, gamma_rad=None, yaw_rate=None)
        self.log.append(record)
        for name, sample in (("GPS", gps), ("airspeed", air), ("attitude", attitude)):
            if sample is None:
                raise SensorUnavailable(f"{name} missing or stale")
        _, (_, ground) = gps
        gamma, rate = attitude[1]
        if air[1] <= 0 or abs(gamma) >= math.pi / 2:
            raise SensorUnavailable("Invalid airspeed or flight-path angle")
        velocity = VelocityMeasurement(*ground, air[1], gamma)
        motion = MotionMeasurement(air[1], gamma, rate)
        stamp = corrected = None
        if frame and frame[1][0] is not None:
            stamp, (captured, origin) = frame
            corrected = NavigationState.from_array(captured.as_array() + (self.displacement - origin))
        record.update(pose_s=stamp, forward_mps=velocity.forward, right_mps=velocity.right,
                      airspeed_mps=air[1], gamma_rad=gamma, yaw_rate=rate)
        self.displacement += dt * np.array([-velocity.forward, velocity.right,
                                             air[1] * math.sin(gamma), rate])
        return velocity, motion, corrected, stamp
