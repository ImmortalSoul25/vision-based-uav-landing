from dataclasses import dataclass
from enum import Enum

import numpy as np

from perception.corner_detection import (
    detect_runway_corners
)

from perception.pose_estimation import (
    estimate_pose
)

from perception.refined_detector import (
    detect_runway_refined
)

from perception.adaptive_geometry import (
    estimate_adaptive_geometry
)


class PerceptionMode(str, Enum):

    FULL_POSE = "FULL_POSE"

    GEOMETRY_ONLY = "GEOMETRY_ONLY"

    LOST = "LOST"


@dataclass
class PerceptionConfig:

    runway_length: float = 150.0
    runway_width: float = 15.0

    max_saturation: int = 40

    max_reprojection_rmse: float = 2.0
    min_area_agreement: float = 0.85

    max_boundary_rmse: float = 3.0
    min_inlier_ratio: float = 0.60

    reference_fraction: float = 0.85
    use_surroundings: bool = False


@dataclass
class PerceptionResult:

    mode: PerceptionMode

    pose: dict | None = None

    geometry: dict | None = None

    corners: np.ndarray | None = None

    reason: str = ""

    @property
    def has_pose(self):

        return (
            self.mode == PerceptionMode.FULL_POSE
            and self.pose is not None
        )

    @property
    def has_geometry(self):

        return self.geometry is not None


def validate_pose(pose, config):

    if pose is None:
        return False

    required_keys = [
        "distance_to_threshold_m",
        "cross_track_error_m",
        "altitude_m",
        "roll_deg",
        "pitch_deg",
        "yaw_deg",
        "reprojection_rmse_px"
    ]

    if not all(key in pose for key in required_keys):
        return False

    values = [pose[key] for key in required_keys]

    if not np.isfinite(values).all():
        return False

    if pose["distance_to_threshold_m"] <= 0:
        return False

    if pose["altitude_m"] <= 0:
        return False

    if not (
        0 <= pose["reprojection_rmse_px"]
        <= config.max_reprojection_rmse
    ):
        return False

    return True


def validate_boundary(boundary, config):

    if boundary is None:
        return False

    # Support common names used by line-fit results.
    rmse = boundary.get(
        "rmse",
        boundary.get("rmse_px")
    )

    ratio = boundary.get("inlier_ratio")

    if rmse is None or ratio is None:
        return False

    if not np.isfinite([rmse, ratio]).all():
        return False

    if not 0 <= rmse <= config.max_boundary_rmse:
        return False

    if not config.min_inlier_ratio <= ratio <= 1:
        return False

    return True


def select_measurement(
    pose=None,
    geometry=None,
    corners=None
):

    if pose is not None:

        return PerceptionResult(
            mode=PerceptionMode.FULL_POSE,
            pose=pose,
            geometry=geometry,
            corners=corners,
            reason="Accepted physical pose"
        )

    if geometry is not None:

        return PerceptionResult(
            mode=PerceptionMode.GEOMETRY_ONLY,
            geometry=geometry,
            reason="Full pose unavailable"
        )

    return PerceptionResult(
        mode=PerceptionMode.LOST,
        reason="No valid runway measurement"
    )


class HybridPerception:

    def __init__(
        self,
        camera_matrix=None,
        config=None
    ):

        self.K = camera_matrix

        self.config = (
            config
            if config is not None
            else PerceptionConfig()
        )

    def process(self, image):

        if image is None or image.size == 0:
            raise ValueError("Empty input image")

        config = self.config

        pose = None
        geometry = None
        corners = None

        debug = {
            "corner_result": None,
            "corner_debug": None,
            "boundary_result": None,
            "boundary_debug": None,
            "pose_status": "Not attempted",
            "geometry_status": "Not attempted"
        }

        # ---------------------------------
        # Branch 1: Full pose estimation
        # ---------------------------------

        corner_result, corner_debug = (
            detect_runway_corners(
                image,
                max_saturation=config.max_saturation,
                use_surroundings=config.use_surroundings
            )
        )

        debug["corner_result"] = corner_result
        debug["corner_debug"] = corner_debug

        if corner_result is None:

            debug["pose_status"] = (
                "Corner detection failed"
            )

        elif self.K is None:

            debug["pose_status"] = (
                "Camera calibration unavailable"
            )

        elif corner_result.get(
            "area_agreement", 0
        ) < config.min_area_agreement:

            debug["pose_status"] = (
                "Insufficient corner area agreement"
            )

        else:

            candidate_corners = corner_result["corners"]

            candidate_pose = estimate_pose(
                candidate_corners,
                self.K,
                runway_length=config.runway_length,
                runway_width=config.runway_width
            )

            if validate_pose(candidate_pose, config):

                pose = candidate_pose
                corners = candidate_corners

                debug["pose_status"] = "Accepted"

            else:

                debug["pose_status"] = (
                    "Pose validation failed"
                )

        # ---------------------------------
        # Branch 2: Boundary geometry
        # ---------------------------------

        boundary_result, boundary_debug = (
            detect_runway_refined(image)
        )

        debug["boundary_result"] = boundary_result
        debug["boundary_debug"] = boundary_debug

        if boundary_result is None:

            debug["geometry_status"] = (
                "Boundary detection failed"
            )

        else:

            left = boundary_result["left"]
            right = boundary_result["right"]

            valid_left = validate_boundary(
                left, config
            )

            valid_right = validate_boundary(
                right, config
            )

            if valid_left and valid_right:

                geometry = estimate_adaptive_geometry(
                    left,
                    right,
                    boundary_debug["left_points"],
                    boundary_debug["right_points"],
                    image.shape,
                    fraction=config.reference_fraction
                )

                if geometry is not None:

                    debug["geometry_status"] = "Accepted"

                else:

                    debug["geometry_status"] = (
                        "Adaptive geometry rejected"
                    )

            else:

                debug["geometry_status"] = (
                    "Boundary quality rejected"
                )

        # ---------------------------------
        # Measurement selection
        # ---------------------------------

        result = select_measurement(
            pose=pose,
            geometry=geometry,
            corners=corners
        )

        return result, debug
