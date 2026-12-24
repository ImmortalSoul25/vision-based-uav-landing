import numpy as np


def create_intrinsic_matrix(
    width=1280,
    height=720,
    horizontal_fov_deg=70
):
    """Create camera intrinsics from image size and FOV."""

    if width <= 0 or height <= 0:
        raise ValueError("Invalid image dimensions")

    if not 0 < horizontal_fov_deg < 180:
        raise ValueError("Invalid field of view")

    fov_rad = np.deg2rad(horizontal_fov_deg)

    fx = width / (
        2 * np.tan(fov_rad / 2)
    )

    # Assume square pixels
    fy = fx

    cx = (width - 1) / 2
    cy = (height - 1) / 2

    K = np.array([
        [fx, 0, cx],
        [0, fy, cy],
        [0, 0, 1]
    ], dtype=np.float64)

    return K


def calculate_fov(K, width, height):
    """Recover horizontal and vertical FOV."""

    fx = K[0, 0]
    fy = K[1, 1]

    horizontal = 2 * np.arctan(
        width / (2 * fx)
    )

    vertical = 2 * np.arctan(
        height / (2 * fy)
    )

    return (
        np.rad2deg(horizontal),
        np.rad2deg(vertical)
    )


if __name__ == "__main__":

    K = create_intrinsic_matrix()

    print("Intrinsic matrix:")
    print(K)

    horizontal, vertical = calculate_fov(
        K, 1280, 720
    )

    print(f"Horizontal FOV: {horizontal:.2f} deg")
    print(f"Vertical FOV: {vertical:.2f} deg")
