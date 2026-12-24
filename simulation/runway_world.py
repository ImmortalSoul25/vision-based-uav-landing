import numpy as np


class RunwayWorld:

    def __init__(
        self,
        length=150.0,
        width=15.0
    ):

        if length <= 0 or width <= 0:
            raise ValueError("Invalid runway dimensions")

        self.length = float(length)
        self.width = float(width)

    def corners(self):
        """Physical corners in texture order."""

        L = self.length
        B = self.width

        return np.array([
            [L, -B / 2, 0],  # Far left
            [L, B / 2, 0],   # Far right
            [0, B / 2, 0],   # Near right
            [0, -B / 2, 0]   # Near left
        ], dtype=float)

    def centreline(self):

        return np.array([
            [0, 0, 0],
            [self.length, 0, 0]
        ], dtype=float)

    def texture_to_world(
        self,
        points,
        texture_gt
    ):
        """Convert top-down texture pixels to world points."""

        points = np.asarray(
            points, dtype=float
        ).reshape(-1, 2)

        corners = texture_gt["corners"]

        u_left, v_top = corners["top_left"]
        u_right, v_bottom = corners["bottom_right"]

        u = points[:, 0]
        v = points[:, 1]

        X = self.length * (
            (v_bottom - v)
            / (v_bottom - v_top)
        )

        Y = self.width * (
            (u - u_left)
            / (u_right - u_left)
            - 0.5
        )

        Z = np.zeros_like(X)

        return np.column_stack((X, Y, Z))
