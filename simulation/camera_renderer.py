import argparse
import json
import cv2
import numpy as np

from pathlib import Path

from camera.camera_model import PinholeCamera

from simulation.runway_generator import (
    generate_runway
)

from simulation.runway_world import (
    RunwayWorld
)

from simulation.perspective_transform import (
    transform_ground_truth
)


class RunwayCameraRenderer:
    border_mode = cv2.BORDER_CONSTANT

    def __init__(
        self,
        camera=None,
        runway=None
    ):

        self.camera = (
            camera if camera is not None
            else PinholeCamera()
        )

        self.runway = (
            runway if runway is not None
            else RunwayWorld()
        )

        self.texture, self.texture_gt = (
            generate_runway()
        )

        self.A = self.texture_to_ground_matrix()

    def texture_to_ground_matrix(self):

        corners = self.texture_gt["corners"]

        ul, vt = corners["top_left"]
        ur, vb = corners["bottom_right"]

        L = self.runway.length
        B = self.runway.width

        A = np.array([
            [
                0,
                -L / (vb - vt),
                L * vb / (vb - vt)
            ],
            [
                B / (ur - ul),
                0,
                -B * ul / (ur - ul) - B / 2
            ],
            [0, 0, 1]
        ], dtype=float)

        return A

    def render(
        self,
        position,
        roll_deg=0,
        pitch_deg=0,
        yaw_deg=0
    ):

        position = np.asarray(
            position, dtype=float
        ).reshape(3)

        if position[2] >= 0:
            raise ValueError(
                "Camera must be above ground"
            )

        R, t = self.camera.extrinsics(
            position,
            roll_deg,
            pitch_deg,
            yaw_deg
        )

        # Ground-plane homography
        H_ground = self.camera.K @ np.column_stack(
            (R[:, 0], R[:, 1], t)
        )

        # Texture-to-image homography
        H = H_ground @ self.A

        # This initial renderer requires all
        # runway corners to be in front of camera.
        corners, valid = (
            self.camera.project_world_points(
                self.runway.corners(),
                position,
                roll_deg,
                pitch_deg,
                yaw_deg
            )
        )

        if not np.all(valid):
            raise ValueError(
                "Runway crosses camera near plane"
            )

        width = self.camera.width
        height = self.camera.height

        grass = (67, 125, 80)
        sky = (205, 185, 150)

        # Warp the runway texture
        image = cv2.warpPerspective(
            self.texture,
            H,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=self.border_mode,
            borderValue=grass
        )

        # Determine which image pixels correspond
        # to rays pointing above the ground.
        u, v = np.meshgrid(
            np.arange(width),
            np.arange(height)
        )

        K = self.camera.K

        ray_x = (
            (u - K[0, 2]) / K[0, 0]
        )

        ray_y = (
            (v - K[1, 2]) / K[1, 1]
        )

        # World Z component of camera rays:
        # d_world = R.T @ d_camera
        world_z = (
            R[0, 2] * ray_x
            + R[1, 2] * ray_y
            + R[2, 2]
        )

        sky_mask = world_z <= 0

        image[sky_mask] = sky

        # Ground truth for evaluation only
        gt = transform_ground_truth(
            self.texture_gt,
            H,
            (width, height)
        )

        gt["aircraft_state"] = {
            "position": position.tolist(),
            "roll_deg": roll_deg,
            "pitch_deg": pitch_deg,
            "yaw_deg": yaw_deg
        }

        gt["physical_runway"] = {
            "length_m": self.runway.length,
            "width_m": self.runway.width
        }

        gt["camera_intrinsics"] = (
            self.camera.K.tolist()
        )

        return image, gt, H


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--distance", type=float, default=60
    )

    parser.add_argument(
        "--altitude", type=float, default=10
    )

    parser.add_argument(
        "--lateral", type=float, default=0
    )

    parser.add_argument(
        "--roll", type=float, default=0
    )

    parser.add_argument(
        "--pitch", type=float, default=-5
    )

    parser.add_argument(
        "--yaw", type=float, default=0
    )

    parser.add_argument(
        "--name", default="physical_runway"
    )

    parser.add_argument(
        "--no-gui", action="store_true"
    )

    args = parser.parse_args()

    renderer = RunwayCameraRenderer()

    position = [
        -args.distance,
        args.lateral,
        -args.altitude
    ]

    image, gt, H = renderer.render(
        position,
        roll_deg=args.roll,
        pitch_deg=args.pitch,
        yaw_deg=args.yaw
    )

    root = Path(__file__).resolve().parent.parent

    output_dir = root / "results" / "physical"

    output_dir.mkdir(
        parents=True, exist_ok=True
    )

    image_path = output_dir / f"{args.name}.png"

    gt_path = output_dir / f"{args.name}_gt.json"

    if not cv2.imwrite(str(image_path), image):
        raise IOError("Failed to save image")

    with open(gt_path, "w") as file:
        json.dump(gt, file, indent=4)

    print("Aircraft position:", position)

    print(
        "Roll, pitch, yaw:",
        args.roll, args.pitch, args.yaw
    )

    print("\nPhysical homography:")
    print(H)

    print("\nProjected runway corners:")

    print(
        json.dumps(gt["corners"], indent=4)
    )

    print("\nSaved:", image_path)
    print("Saved:", gt_path)

    if not args.no_gui:

        cv2.namedWindow(
            "Physical Camera",
            cv2.WINDOW_NORMAL
        )

        cv2.imshow("Physical Camera", image)

        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
