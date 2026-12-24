import cv2
import numpy as np

from scipy.spatial.transform import Rotation

from camera.rotations import body_to_camera_rotation


CORNER_ORDER = [
    "top_left",
    "top_right",
    "bottom_right",
    "bottom_left"
]


def runway_object_points(
    runway_length=150.0,
    runway_width=15.0
):
    """
    Return physical runway corners in world coordinates.

    World frame:
        X: along runway
        Y: right
        Z: down

    Order:
        far-left, far-right,
        near-right, near-left
    """

    if runway_length <= 0 or runway_width <= 0:
        raise ValueError("Invalid runway dimensions")

    half_width = runway_width / 2.0

    return np.array([
        [runway_length, -half_width, 0],
        [runway_length,  half_width, 0],
        [0,              half_width, 0],
        [0,             -half_width, 0]
    ], dtype=np.float64)


def calculate_reprojection_error(
    object_points,
    image_points,
    rvec,
    tvec,
    K,
    dist_coeffs=None
):
    """
    Calculate point-wise reprojection RMSE.
    """

    projected, _ = cv2.projectPoints(
        object_points,
        rvec,
        tvec,
        K,
        dist_coeffs
    )

    projected = projected.reshape(-1, 2)

    residuals = projected - image_points

    squared_errors = np.sum(
        residuals ** 2,
        axis=1
    )

    rmse = np.sqrt(
        np.mean(squared_errors)
    )

    return float(rmse), projected


def estimate_pose(
    image_points,
    K,
    runway_length=150.0,
    runway_width=15.0,
    dist_coeffs=None
):
    """
    Estimate aircraft pose from four runway corners.

    Returns None if no physically valid pose
    can be recovered.
    """

    image_points = np.asarray(
        image_points,
        dtype=np.float64
    )

    K = np.asarray(K, dtype=np.float64)

    if image_points.shape != (4, 2):
        raise ValueError(
            "Expected four image points of shape (4, 2)"
        )

    if not np.isfinite(image_points).all():
        raise ValueError("Invalid image points")

    if K.shape != (3, 3):
        raise ValueError("K must have shape (3, 3)")

    if not np.isfinite(K).all():
        raise ValueError("Invalid intrinsic matrix")

    if K[0, 0] <= 0 or K[1, 1] <= 0:
        raise ValueError("Invalid focal length")

    contour = image_points.astype(
        np.float32
    ).reshape(-1, 1, 2)

    if not cv2.isContourConvex(contour):
        return None

    if cv2.contourArea(contour) < 1.0:
        return None

    object_points = runway_object_points(
        runway_length,
        runway_width
    )

    if dist_coeffs is None:
        dist_coeffs = np.zeros(
            (5, 1), dtype=np.float64
        )

    # IPPE can produce multiple pose candidates.
    try:
        count, rvecs, tvecs, _ = cv2.solvePnPGeneric(
            object_points,
            image_points,
            K,
            dist_coeffs,
            flags=cv2.SOLVEPNP_IPPE
        )
    except cv2.error:
        return None

    if count == 0:
        return None

    candidates = []

    for rvec, tvec in zip(rvecs, tvecs):

        if not (
            np.isfinite(rvec).all()
            and np.isfinite(tvec).all()
        ):
            continue

        # Refine the initial pose.
        try:
            rvec, tvec = cv2.solvePnPRefineLM(
                object_points,
                image_points,
                K,
                dist_coeffs,
                rvec.copy(),
                tvec.copy()
            )
        except cv2.error:
            continue

        if not (
            np.isfinite(rvec).all()
            and np.isfinite(tvec).all()
        ):
            continue

        R_cw, _ = cv2.Rodrigues(rvec)

        # Camera position in world coordinates.
        position = (
            -R_cw.T @ tvec
        ).reshape(3)

        # Check that all runway points
        # lie in front of the camera.
        camera_points = (
            R_cw @ object_points.T + tvec
        ).T

        if np.any(camera_points[:, 2] <= 0):
            continue

        # Aircraft must be above the runway.
        if position[2] >= 0:
            continue

        # Calculate reprojection error.
        rmse, projected = (
            calculate_reprojection_error(
                object_points,
                image_points,
                rvec,
                tvec,
                K,
                dist_coeffs
            )
        )

        # Convert camera orientation to
        # aircraft body orientation.
        R_cb = body_to_camera_rotation()

        R_wb = R_cw.T @ R_cb

        roll, pitch, yaw = (
            Rotation.from_matrix(R_wb)
            .as_euler("xyz", degrees=True)
        )

        candidates.append({
            "position": position,

            "distance_to_threshold_m":
                float(-position[0]),

            "cross_track_error_m":
                float(position[1]),

            "altitude_m":
                float(-position[2]),

            "roll_deg": float(roll),
            "pitch_deg": float(pitch),
            "yaw_deg": float(yaw),

            "R_cw": R_cw,
            "R_wb": R_wb,

            "rvec": rvec,
            "tvec": tvec,

            "reprojection_rmse_px": rmse,
            "projected_points": projected
        })

    if not candidates:
        return None

    # Select the physically valid candidate
    # with minimum reprojection error.
    candidates.sort(
        key=lambda pose: pose["reprojection_rmse_px"]
    )

    best = candidates[0]

    best["valid_candidate_count"] = len(candidates)

    best["candidate_errors_px"] = [
        c["reprojection_rmse_px"]
        for c in candidates
    ]

    return best