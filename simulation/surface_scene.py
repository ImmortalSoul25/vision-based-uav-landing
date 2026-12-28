"""Synthetic surface variants on the existing metric runway homography."""

from dataclasses import dataclass

import cv2
import numpy as np

from camera.camera_model import PinholeCamera
from simulation.camera_renderer import RunwayCameraRenderer


SURFACES = ("asphalt", "concrete", "tar", "track", "grass")
CONTROLS = ("uniform_grass", "continuous_road")
LIGHTING = ("day", "dim", "shadow", "haze")


@dataclass(frozen=True)
class Scene:
    surface: str
    lighting: str = "day"
    seed: int = 41

    def __post_init__(self):
        if self.surface not in SURFACES + CONTROLS or self.lighting not in LIGHTING:
            raise ValueError("Unknown surface or lighting")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("Expected a nonnegative texture seed")


def paint_texture(original: np.ndarray, corners: dict, scene: Scene) -> np.ndarray:
    """Paint the top-down strip. Maintain a fixed texture throughout a run."""
    left, top = corners["top_left"]
    right, bottom = corners["bottom_right"]
    if scene.surface == "continuous_road":
        top, bottom = 0, len(original) - 1
    ground = np.full_like(original, (67, 125, 80))
    strip = ground[top:bottom + 1, left:right + 1]
    colors = {
        "asphalt": (78, 79, 81), "concrete": (168, 173, 177),
        "tar": (47, 49, 51), "track": (53, 68, 164),
        "grass": (84, 148, 143), "continuous_road": (47, 49, 51),
    }
    if scene.surface != "uniform_grass":
        strip[:] = colors[scene.surface]
    if scene.surface in ("asphalt", "concrete"):
        markings = original[top:bottom + 1, left:right + 1, 0] == 255
        strip[markings] = (226, 228, 231)
    elif scene.surface == "track":
        for column in np.linspace(5, strip.shape[1] - 6, 9, dtype=int):
            strip[:, column - 1:column + 2] = (220, 220, 220)
    elif scene.surface == "grass":
        for start in range(0, len(strip), 64):
            strip[start:start + 32] += 7
    rng = np.random.default_rng(scene.seed)
    grain = rng.normal(0, 4, ground.shape[:2]).astype(np.float32)
    patches = cv2.resize(rng.normal(0, 5, (36, 64)).astype(np.float32),
                         (ground.shape[1], ground.shape[0]), interpolation=cv2.INTER_CUBIC)
    texture = ground.astype(np.float32) + (grain + patches)[:, :, None]
    if scene.lighting == "shadow":
        # A stationary oblique shadow projects with the ground plane.
        y, x = np.ogrid[:len(ground), :ground.shape[1]]
        texture[np.abs(y - 0.35 * x - 230) < 75] *= 0.43
    return np.clip(texture, 0, 255).astype(np.uint8)


class SurfaceRenderer(RunwayCameraRenderer):
    """Return geometric evaluation labels and the rendered BGR image separately."""

    def __init__(self, scene: Scene):
        super().__init__(camera=PinholeCamera(horizontal_fov_deg=90))
        self.scene = scene
        self.texture = paint_texture(self.texture, self.texture_gt["corners"], scene)
        self.border_mode = cv2.BORDER_REPLICATE

    def render(self, *args, **kwargs):
        image, labels, transform = super().render(*args, **kwargs)
        if self.scene.surface not in ("asphalt", "concrete"):
            for key in ("left_edge", "right_edge", "centreline"):
                labels.pop(key, None)
        if self.scene.surface in CONTROLS:
            for key in ("corners", "runway_center", "physical_runway"):
                labels.pop(key, None)
        if self.scene.lighting == "dim":
            image = cv2.convertScaleAbs(image, alpha=0.48)
        elif self.scene.lighting == "haze":
            image = cv2.convertScaleAbs(image, alpha=0.55, beta=95)
            image = cv2.GaussianBlur(image, (5, 5), 1.0)
        return image, labels, transform
