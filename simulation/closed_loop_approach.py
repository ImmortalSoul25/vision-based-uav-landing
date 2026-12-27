"""Run the existing approach controller against simulated navigation sources."""

from dataclasses import dataclass
from enum import Enum
import math
from time import perf_counter
from typing import Callable

import numpy as np

from camera.onboard_camera import OnboardCamera
from dynamics.aircraft_state import AircraftCommand, AircraftConfig, AircraftState
from dynamics.fixed_wing import FixedWingAircraft
from estimation.state_estimator import (
    EstimatorConfig, EstimatorStatus, NavigationState, StateEstimator,
)
from guidance.controller import ApproachController, GuidanceConfig, GuidanceMeasurement
from guidance.test_guidance import SCENARIOS
from perception.hybrid_perception import (
    HybridPerception, PerceptionConfig, PerceptionMode, PerceptionResult, validate_pose,
)
from simulation.evaluate_dynamic_estimation import (
    create_motion_measurement, perception_to_measurement,
)
from simulation.onboard_renderer import OnboardRunwayRenderer


class NavigationMode(str, Enum):
    GROUND_TRUTH = "ground_truth"
    RAW_VISION = "raw_vision"
    FILTERED_VISION = "filtered_vision"


class Termination(str, Enum):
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


@dataclass(frozen=True)
class ApproachRun:
    samples: list[ApproachSample]
    termination: Termination
    reason: str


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
    )
    controller = ApproachController(guidance_config)
    estimator = (
        StateEstimator(estimator_config) if mode is NavigationMode.FILTERED_VISION else None
    )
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
    # Use full integration steps only, without stepping past the time limit.
    step_limit = math.floor(max_time / dt + 1e-12)
    for tick in range(step_limit + 1):
        time_s = tick * dt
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
            return ApproachRun(samples, end, end.value)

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
                image = camera.capture(state)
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

        correction = None
        estimation_ms = None
        if estimator is not None:
            start = perf_counter()
            telemetry = _telemetry_row(state, time_s)
            if previous_telemetry is not None:
                interval = time_s - previous_telemetry["time"]
                estimator.predict(
                    create_motion_measurement(previous_telemetry, telemetry), interval,
                )
            previous_telemetry = telemetry
            expired = (
                last_observation_time is not None
                and time_s - last_observation_time > estimator.config.max_prediction_time + 1e-12
            )
            if raw_pose is not None and not expired:
                correction = estimator.correct(raw_pose)
                if correction:
                    last_observation_time = time_s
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
        if nav is None:
            stop = Termination.NAVIGATION_UNAVAILABLE
            stop_reason = (
                f"Estimator {estimator.status.value}"
                if estimator is not None else reason or "No usable metric pose"
            )
        elif not np.isfinite(nav.as_array()).all() or nav.distance < 0 or nav.altitude < 0:
            stop = Termination.INVALID_NAVIGATION
            stop_reason = "Navigation state outside guidance domain"
        else:
            command, _ = controller.compute_command(GuidanceMeasurement(
                nav.distance, nav.cross_track, nav.altitude, math.degrees(nav.yaw),
            ))

        samples.append(ApproachSample(
            time_s, state, command, nav, raw_pose, camera_due,
            result.mode if result is not None else None, reason, reprojection,
            estimator.status if estimator is not None else None, age, correction,
            estimator.last_rejection_reason if correction is False else None,
            render_ms, perception_ms, estimation_ms, fault,
        ))
        if stop is not None:
            return ApproachRun(samples, stop, stop_reason)
        aircraft.step(command, dt=dt, method="rk4")

    raise RuntimeError("Approach ended without a termination record")
