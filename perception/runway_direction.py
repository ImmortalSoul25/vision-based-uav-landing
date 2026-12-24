import numpy as np

from camera.rotations import (
    body_to_camera_rotation
)


def estimate_runway_direction(
    vanishing_point,
    K
):
    """
    Estimate the runway's 3D direction using
    a calibrated camera and vanishing point.

    Assumes a forward-facing camera.
    """

    vp = np.asarray(
        vanishing_point, dtype=float
    ).reshape(2)

    if not np.isfinite(vp).all():
        raise ValueError("Invalid vanishing point")

    homogeneous_vp = np.array([
        vp[0],
        vp[1],
        1.0
    ])

    # Equivalent to inv(K) @ homogeneous_vp,
    # without explicitly calculating the inverse.
    direction_camera = np.linalg.solve(
        K, homogeneous_vp
    )

    direction_camera /= np.linalg.norm(
        direction_camera
    )

    R_cb = body_to_camera_rotation()

    direction_body = (
        R_cb.T @ direction_camera
    )

    dx, dy, dz = direction_body

    horizontal_angle = np.rad2deg(
        np.arctan2(dy, dx)
    )

    elevation_angle = np.rad2deg(
        np.arctan2(
            -dz,
            np.hypot(dx, dy)
        )
    )

    return {
        "direction_camera": direction_camera,
        "direction_body": direction_body,
        "horizontal_angle_deg": horizontal_angle,
        "elevation_angle_deg": elevation_angle
    }


if __name__ == "__main__":

    from camera.intrinsics import (
        create_intrinsic_matrix
    )

    K = create_intrinsic_matrix()

    scenarios = {
        "centered": [640.118, 279.657],
        "offset_right": [639.941, 279.623],
        "yaw_right": [478.209, 281.059],
        "banked": [623.078, 281.843]
    }

    for name, vp in scenarios.items():

        result = estimate_runway_direction(vp, K)

        print(f"\n{name.upper()}")

        print(
            "Horizontal angle:",
            round(result["horizontal_angle_deg"], 3)
        )

        print(
            "Elevation angle:",
            round(result["elevation_angle_deg"], 3)
        )