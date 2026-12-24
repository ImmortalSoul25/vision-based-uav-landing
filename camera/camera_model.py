import numpy as np

from camera.intrinsics import (
    create_intrinsic_matrix
)

from camera.rotations import (
    body_to_world_rotation,
    body_to_camera_rotation
)


class PinholeCamera:

    def __init__(
        self,
        width=1280,
        height=720,
        horizontal_fov_deg=70
    ):

        self.width = width
        self.height = height

        self.K = create_intrinsic_matrix(
            width,
            height,
            horizontal_fov_deg
        )

    def extrinsics(
        self,
        position,
        roll_deg=0,
        pitch_deg=0,
        yaw_deg=0
    ):
        """Calculate world-to-camera R and t."""

        C = np.asarray(
            position, dtype=float
        ).reshape(3)

        R_wb = body_to_world_rotation(
            roll_deg,
            pitch_deg,
            yaw_deg
        )

        R_cb = body_to_camera_rotation()

        R_cw = R_cb @ R_wb.T

        t = -R_cw @ C

        return R_cw, t

    def world_to_camera(
        self,
        points,
        position,
        roll_deg=0,
        pitch_deg=0,
        yaw_deg=0
    ):

        points = np.asarray(
            points, dtype=float
        ).reshape(-1, 3)

        R, t = self.extrinsics(
            position,
            roll_deg,
            pitch_deg,
            yaw_deg
        )

        camera_points = (
            R @ points.T
        ).T + t

        return camera_points

    def project_camera_points(
        self,
        camera_points,
        near_plane=0.1
    ):
        """Project camera coordinates to pixels."""

        camera_points = np.asarray(
            camera_points, dtype=float
        ).reshape(-1, 3)

        depths = camera_points[:, 2]

        valid = (
            (depths > near_plane)
            & np.isfinite(camera_points).all(axis=1)
        )

        pixels = np.full(
            (len(camera_points), 2),
            np.nan
        )

        if np.any(valid):

            homogeneous = (
                self.K @ camera_points[valid].T
            ).T

            pixels[valid] = (
                homogeneous[:, :2]
                / homogeneous[:, 2:3]
            )

        return pixels, valid

    def project_world_points(
        self,
        points,
        position,
        roll_deg=0,
        pitch_deg=0,
        yaw_deg=0
    ):

        camera_points = self.world_to_camera(
            points,
            position,
            roll_deg,
            pitch_deg,
            yaw_deg
        )

        pixels, valid = self.project_camera_points(
            camera_points
        )

        return pixels, valid

    def projection_matrix(
        self,
        position,
        roll_deg=0,
        pitch_deg=0,
        yaw_deg=0
    ):

        R, t = self.extrinsics(
            position,
            roll_deg,
            pitch_deg,
            yaw_deg
        )

        extrinsic = np.column_stack(
            (R, t)
        )

        return self.K @ extrinsic


if __name__ == "__main__":

    camera = PinholeCamera()

    position = [-100, 3, -12]

    world_points = np.array([
        [0, 0, 0],
        [0, -7.5, 0],
        [0, 7.5, 0],
        [150, -7.5, 0],
        [150, 7.5, 0]
    ])

    pixels, valid = camera.project_world_points(
        world_points,
        position
    )

    print("Projected points:")

    for point, pixel, ok in zip(
        world_points, pixels, valid
    ):

        print(
            f"World: {point} "
            f"-> Pixel: {np.round(pixel, 2)} "
            f"Valid: {ok}"
        )

    print("\nProjection matrix:")

    print(
        camera.projection_matrix(position)
    )
