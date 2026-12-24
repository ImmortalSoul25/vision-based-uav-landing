import numpy as np


def rotation_x(angle):

    c = np.cos(angle)
    s = np.sin(angle)

    return np.array([
        [1, 0, 0],
        [0, c, -s],
        [0, s, c]
    ], dtype=float)


def rotation_y(angle):

    c = np.cos(angle)
    s = np.sin(angle)

    return np.array([
        [c, 0, s],
        [0, 1, 0],
        [-s, 0, c]
    ], dtype=float)


def rotation_z(angle):

    c = np.cos(angle)
    s = np.sin(angle)

    return np.array([
        [c, -s, 0],
        [s, c, 0],
        [0, 0, 1]
    ], dtype=float)


def body_to_world_rotation(
    roll_deg=0,
    pitch_deg=0,
    yaw_deg=0
):
    """Aircraft body-to-world rotation matrix."""

    roll, pitch, yaw = np.deg2rad([
        roll_deg,
        pitch_deg,
        yaw_deg
    ])

    R = (
        rotation_z(yaw)
        @ rotation_y(pitch)
        @ rotation_x(roll)
    )

    return R


def body_to_camera_rotation():
    """Forward-facing camera axis conversion."""

    return np.array([
        [0, 1, 0],
        [0, 0, 1],
        [1, 0, 0]
    ], dtype=float)


if __name__ == "__main__":

    R = body_to_world_rotation(
        roll_deg=10,
        pitch_deg=5,
        yaw_deg=15
    )

    print("Body-to-world rotation:")
    print(R)

    print("\nR transpose times R:")
    print(np.round(R.T @ R, 6))

    print("\nDeterminant:")
    print(np.linalg.det(R))
