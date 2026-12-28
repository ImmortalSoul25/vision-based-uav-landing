"""Run the existing approach controller against simulated navigation sources."""

from dataclasses import dataclass, replace
from enum import Enum
import math
from time import perf_counter
from typing import Callable

import numpy as np

from camera.onboard_camera import OnboardCamera
from dynamics.aircraft_state import AircraftCommand, AircraftConfig, AircraftState
from dynamics.fixed_wing import FixedWingAircraft
from dynamics.wind import WindProfile
from estimation.kalman_estimator import KalmanConfig, KalmanEstimator
from estimation.range_calibration import correct_distance
from estimation.state_estimator import (
    EstimatorConfig, EstimatorStatus, NavigationState, StateEstimator,
)
from guidance.controller import ApproachController, GuidanceConfig, GuidanceMeasurement
from guidance.lateral_prediction import LateralPrediction
from guidance.test_guidance import SCENARIOS
from guidance.wind_guidance import InfeasiblePath, VelocityMeasurement, wind_command
from perception.hybrid_perception import (
    HybridPerception, PerceptionConfig, PerceptionMode, PerceptionResult, validate_pose,
)
from simulation.evaluate_dynamic_estimation import (
    create_motion_measurement, perception_to_measurement,
)
from simulation.onboard_renderer import OnboardRunwayRenderer
from simulation.sensors import SensorSuite, SensorUnavailable
from simulation.threshold_transition import crossing_offset


class NavigationMode(str, Enum):
    GROUND_TRUTH = "ground_truth"
    RAW_VISION = "raw_vision"
    FILTERED_VISION = "filtered_vision"


class Termination(str, Enum):
    GO_AROUND = "GO_AROUND"
    INFEASIBLE_PATH = "INFEASIBLE_PATH"
    THRESHOLD_REACHED = "THRESHOLD_REACHED"
    GROUND_CONTACT = "GROUND_CONTACT"
    TIMEOUT = "TIMEOUT"
    NAVIGATION_UNAVAILABLE = "NAVIGATION_UNAVAILABLE"
    INVALID_NAVIGATION = "INVALID_NAVIGATION"


@dataclass(frozen=True)
class ApproachSample:
    time_s: float
    truth: AircraftState
    command: AircraftCommand | None
    navigation: NavigationState | None = None
    raw_pose: NavigationState | None = None
    camera_due: bool = False
    perception_mode: PerceptionMode | None = None
    perception_reason: str = ""
    reprojection_rmse_px: float | None = None
    estimator_status: EstimatorStatus | None = None
    observation_age_s: float | None = None
    correction_accepted: bool | None = None
    rejection_reason: str | None = None
    render_ms: float | None = None
    perception_ms: float | None = None
    estimation_ms: float | None = None
    measurement_fault: str = ""
    velocity: VelocityMeasurement | None = None
    std: tuple | None = None
    nis: float | None = None
    gain: tuple | None = None
    estimated_crossing_s: float | None = None


@dataclass(frozen=True)
class ApproachRun:
    samples: list[ApproachSample]
    termination: Termination
    reason: str
    wind: WindProfile = WindProfile()


def scenario_state(name: str) -> AircraftState:
    """Use the same initial state as the original truth-guided baseline."""
    values = SCENARIOS[name]
    return AircraftState(
        distance_m=values["distance_m"],
        cross_track_m=values["cross_track_m"],
        altitude_m=values["altitude_m"],
        yaw_rad=math.radians(values["yaw_deg"]),
    )


def _telemetry_row(state: AircraftState, time_s: float) -> dict[str, float]:
    return {
        "time": time_s, "airspeed": state.airspeed_mps,
        "gamma": state.gamma_deg, "yaw": state.yaw_deg,
    }


def run_approach(
    initial_state: AircraftState,
    mode: NavigationMode | str,
    *,
    guidance_config: GuidanceConfig | None = None,
    aircraft_config: AircraftConfig | None = None,
    wind: WindProfile = WindProfile(),
    compensate_wind: bool = False,
    sensors: SensorSuite | None = None,
    kalman: KalmanConfig | None = None,
    calibrate_distance: bool = False,
    transition_guard: bool = False,
    arrival_guard: bool = False,
    lateral: LateralPrediction | None = None,
    start_s: float = 0.0,
    monitor: Callable[[NavigationState, VelocityMeasurement, float | None], str | None] | None = None,
    estimator_config: EstimatorConfig | None = None,
    renderer: OnboardRunwayRenderer | None = None,
    process_image: Callable[[np.ndarray], tuple[PerceptionResult, dict]] | None = None,
    measurement_fault: Callable[
        [int, PerceptionResult], tuple[PerceptionResult, str]
    ] | None = None,
    dt: float = 0.05,
    camera_stride: int = 2,
    max_time: float = 30.0,
    outage: tuple[float, float] | None = None,
) -> ApproachRun:
    """Advance one trajectory, recording the inputs to each command and final state.

    A camera outage suppresses frames in the half-open simulated time interval.
    The optional image processor receives pixels only. Ideal motion telemetry
    is generated from the preceding simulated integration interval.
    The optional experiment hook receives the camera slot index and visual
    result and returns the delivered result and a fault label.
    """
    mode = NavigationMode(mode)
    if lateral is not None and not arrival_guard:
        raise ValueError("Predictive lateral feedback requires the arrival guard")
    if arrival_guard and (sensors is None or monitor is None):
        raise ValueError("Arrival guard requires sensor telemetry and stability monitoring")
    if transition_guard and (mode is not NavigationMode.FILTERED_VISION or monitor is None):
        raise ValueError("Threshold guard requires monitored filtered navigation")
    if calibrate_distance:
        if mode is not NavigationMode.FILTERED_VISION or renderer is None:
            raise ValueError("Range calibration requires the synthetic filtered camera")
        scene = renderer.renderer
        dimensions = (scene.camera.width, scene.camera.height, scene.runway.length, scene.runway.width)
        if dimensions != (1280, 720, 150, 15) or not math.isclose(scene.camera.K[0, 0], 640):
            raise ValueError("Range calibration only supports the 90 degree synthetic setup")
    if kalman and kalman.range_noise and not calibrate_distance:
        raise ValueError("Range noise requires corrected measurements")
    if sensors is not None:
        if mode is not NavigationMode.FILTERED_VISION or not compensate_wind:
            raise ValueError("Sensor trials require compensated filtered vision")
        sensors.begin_approach()
    if not math.isfinite(start_s) or start_s < 0:
        raise ValueError("Invalid start time")
    if monitor is not None and not compensate_wind:
        raise ValueError("Stability monitor requires velocity measurements")
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive")
    if not math.isfinite(max_time) or max_time <= 0:
        raise ValueError("max_time must be finite and positive")
    if type(camera_stride) is not int or camera_stride < 1:
        raise ValueError("camera_stride must be a positive integer")
    if outage is not None and not (
        all(math.isfinite(t) for t in outage) and 0 <= outage[0] < outage[1]
    ):
        raise ValueError("outage must be a finite interval with 0 <= start < end")

    aircraft = FixedWingAircraft(
        AircraftState.from_vector(initial_state.to_vector()), aircraft_config,
        wind=wind,
    )
    aircraft.time = start_s
    controller = ApproachController(guidance_config)
    estimator = None
    if kalman is not None:
        if mode is not NavigationMode.FILTERED_VISION or not compensate_wind:
            raise ValueError("Kalman trials require compensated filtered vision")
        estimator = KalmanEstimator(kalman, estimator_config)
    elif mode is NavigationMode.FILTERED_VISION:
        estimator = StateEstimator(estimator_config)
    camera = None
    perception_config = None
    if mode is not NavigationMode.GROUND_TRUTH:
        renderer = renderer if renderer is not None else OnboardRunwayRenderer()
        camera = OnboardCamera(renderer, alpha_deg=aircraft.config.alpha_deg)
        scene = renderer.renderer
        perception_config = PerceptionConfig(
            runway_length=scene.runway.length, runway_width=scene.runway.width,
        )
        if process_image is None:
            process_image = HybridPerception(scene.camera.K, perception_config).process

    samples = []
    held_pose = None
    last_observation_time = None
    previous_telemetry = None
    previous_ground = None
    previous_motion = None
    # Use full integration steps only, without stepping past the time limit.
    step_limit = math.floor(max_time / dt + 1e-12)
    for tick in range(step_limit + 1):
        time_s = start_s + tick * dt
        state = aircraft.state
        if state.altitude_m <= 0:
            end = Termination.GROUND_CONTACT
        elif state.distance_m <= 0:
            end = Termination.THRESHOLD_REACHED
        elif tick == step_limit:
            end = Termination.TIMEOUT
        else:
            end = None
        if end is not None:
            samples.append(ApproachSample(time_s, state, None))
            return ApproachRun(samples, end, end.value, wind)

        camera_due = camera is not None and tick % camera_stride == 0
        raw_pose = None
        result = None
        render_ms = perception_ms = reprojection = None
        reason = ""
        fault = ""
        if camera_due:
            if outage is not None and outage[0] <= time_s < outage[1]:
                reason = "Simulated camera outage"
            else:
                start = perf_counter()
                try:
                    image = camera.capture(state)
                except ValueError as error:
                    if str(error) != "Runway crosses camera near plane":
                        raise
                    # The planar renderer cannot produce a frame in this geometry.
                    result = PerceptionResult(PerceptionMode.LOST, reason=str(error))
                else:
                    rendered = perf_counter()
                    result, _ = process_image(image)
                    render_ms = (rendered - start) * 1000
                    perception_ms = (perf_counter() - rendered) * 1000
                if measurement_fault is not None:
                    result, fault = measurement_fault(tick // camera_stride, result)
                reason = result.reason
                if result.has_pose:
                    if validate_pose(result.pose, perception_config):
                        raw_pose = perception_to_measurement(result)
                        reprojection = result.pose["reprojection_rmse_px"]
                    else:
                        reason = "Invalid metric pose"
            held_pose = raw_pose

        velocity = None
        delivered, stamp = raw_pose, time_s
        if calibrate_distance and raw_pose is not None:
            # Fit from simulation.calibrate_range. Preserve raw capture in the log.
            delivered = replace(raw_pose, distance=correct_distance(raw_pose.distance))
        if sensors is not None:
            try:
                velocity, motion, delivered, stamp = sensors.observe(
                    state, wind, time_s, delivered, dt, aircraft.config.gravity,
                )
            except SensorUnavailable as error:
                samples.append(ApproachSample(time_s, state, None, camera_due=camera_due))
                return ApproachRun(samples, Termination.NAVIGATION_UNAVAILABLE, str(error), wind)
        elif compensate_wind:
            # Ideal GPS-like velocity sensor in runway coordinates.
            speed, track = wind.ground_motion(state, time_s)
            angle = math.radians(track) if speed else 0.0
            velocity = VelocityMeasurement(
                speed * math.cos(angle), speed * math.sin(angle),
                state.airspeed_mps, state.gamma_rad,
            )
        correction = None
        estimation_ms = None
        if estimator is not None:
            start = perf_counter()
            if sensors is not None:
                if previous_motion is not None:
                    estimator.predict(previous_motion, dt, ground_velocity=previous_ground)
                previous_motion = motion
            else:
                telemetry = _telemetry_row(state, time_s)
                if previous_telemetry is not None:
                    interval = time_s - previous_telemetry["time"]
                    estimator.predict(
                        create_motion_measurement(previous_telemetry, telemetry), interval,
                        ground_velocity=previous_ground,
                    )
                previous_telemetry = telemetry
            if velocity is not None:
                previous_ground = (velocity.forward, velocity.right)
            expired = (
                last_observation_time is not None
                and time_s - last_observation_time > estimator.config.max_prediction_time + 1e-12
            )
            if delivered is not None and not expired and time_s - stamp <= estimator.config.max_prediction_time + 1e-12:
                if kalman is None:
                    correction = estimator.correct(delivered)
                else:
                    correction = estimator.correct(delivered, age_s=time_s - stamp)
                    if estimator.pending is not None:
                        reason = "Awaiting confirmation"
                        correction = None
                if correction:
                    last_observation_time = stamp
                    estimator.time_since_update = time_s - stamp
            age = None if last_observation_time is None else time_s - last_observation_time
            nav = estimator.state
            # Enforce both the estimator status and the timestamp-based age limit.
            if expired or estimator.status is EstimatorStatus.UNRELIABLE:
                nav = None
            estimation_ms = (perf_counter() - start) * 1000
        elif mode is NavigationMode.RAW_VISION:
            nav = held_pose
            if raw_pose is not None:
                last_observation_time = time_s
            age = None if last_observation_time is None else time_s - last_observation_time
        else:
            age = None
            nav = NavigationState(
                state.distance_m, state.cross_track_m, state.altitude_m, state.yaw_rad,
            )

        command = None
        stop = None
        offset = None
        if (transition_guard and nav is not None and nav.distance <= 0 and samples
                and correction is None and samples[-1].estimated_crossing_s is None
                and velocity.forward > 0 and samples[-1].command is not None):
            previous = samples[-1]
            offset = crossing_offset(
                previous.navigation.distance, nav.distance, previous.velocity.forward, dt,
                math.sqrt(estimator.variance[0]) if kalman else None,
            )
        if nav is None:
            stop = Termination.NAVIGATION_UNAVAILABLE
            stop_reason = (
                f"Estimator {estimator.status.value}"
                if estimator is not None else reason or "No usable metric pose"
            )
        elif not np.isfinite(nav.as_array()).all() or nav.altitude < 0:
            stop = Termination.INVALID_NAVIGATION
            stop_reason = "Navigation state outside guidance domain"
        elif (nav.distance < 0 and offset is None) or (
            transition_guard and samples and samples[-1].estimated_crossing_s is not None
        ):
            stop = Termination.INVALID_NAVIGATION
            stop_reason = "Navigation state outside guidance domain"
        else:
            measurement = GuidanceMeasurement(
                0.0 if offset is not None else nav.distance,
                nav.cross_track, nav.altitude, math.degrees(nav.yaw),
            )
            if velocity is None:
                command, _ = controller.compute_command(measurement)
            else:
                try:
                    command = wind_command(controller, measurement, velocity)
                    if offset is not None:
                        command = samples[-1].command
                except InfeasiblePath as error:
                    stop = Termination.INFEASIBLE_PATH
                    stop_reason = str(error)

        corridor_miss = False
        if lateral is not None and command is not None and offset is None:
            bank, corridor_miss = lateral.compute(
                nav.cross_track, nav.distance, velocity.forward, velocity.right,
                time_s - sensors.gps.latest[0], motion.yaw_rate, velocity.airspeed,
                aircraft.config.tau_roll, aircraft.config.gravity, controller.config.max_bank_deg,
            )
            command = replace(command, roll_deg=bank)
        if monitor is not None and command is not None:
            decision = monitor(nav, velocity, age)
            if corridor_miss and not decision:
                decision = "Projected corridor miss"
            if arrival_guard and not decision:
                from simulation.arrival import check_arrival
                decision = check_arrival(nav, velocity, motion.yaw_rate, command, aircraft.config)
            if decision:
                stop, stop_reason, command = Termination.GO_AROUND, decision, None
        samples.append(ApproachSample(
            time_s, state, command, nav, raw_pose, camera_due,
            result.mode if result is not None else None, reason, reprojection,
            estimator.status if estimator is not None else None, age, correction,
            estimator.last_rejection_reason if correction is False else None,
            render_ms, perception_ms, estimation_ms, fault, velocity,
            tuple(np.sqrt(estimator.variance)) if kalman and estimator.initialized else None,
            estimator.nis if kalman else None,
            tuple(estimator.gain) if kalman and estimator.gain is not None else None,
            time_s + offset if offset is not None and command is not None else None,
        ))
        if stop is not None:
            return ApproachRun(samples, stop, stop_reason, wind)
        aircraft.step(command, dt=dt, method="rk4")

    raise RuntimeError("Approach ended without a termination record")
