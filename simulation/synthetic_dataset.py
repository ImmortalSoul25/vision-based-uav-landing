"""13.2K.1 Seeded flat-ground image and pixel-label generation for offline review."""
import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import cv2
import numpy as np

from camera.camera_model import PinholeCamera
from camera.onboard_camera import CameraPose
from real_video.dataset import digest
from real_video.dataset_review import finish
from real_video.prepare_dataset import checked_write, record_image
from real_video.verify_dataset import verify

KINDS = ("campus", "junction", "track", "marked", "unmarked", "curve_only")


@dataclass(frozen=True)
class Scene:
    kind: str
    width_m: float
    length_m: float
    lanes: int = 6
    side: int = 1

    def __post_init__(self):
        if (self.kind not in KINDS or not np.isfinite([self.width_m, self.length_m]).all()
                or min(self.width_m, self.length_m) <= 0 or self.side not in (-1, 1)
                or not isinstance(self.lanes, int) or self.lanes < 1):
            raise ValueError("Invalid synthetic surface")


def ground(camera: PinholeCamera, pose: CameraPose):
    """Intersect forward pixel rays with z=0 in the project's down-positive world."""
    if not np.isfinite(list(asdict(pose).values())).all() or pose.altitude_m <= 0:
        raise ValueError("Invalid pose")
    origin = np.array([-pose.distance_m, pose.cross_track_m, -pose.altitude_m])
    rotation, _ = camera.extrinsics(origin, pose.roll_deg, pose.pitch_deg, pose.yaw_deg)
    matrix = rotation.T @ np.linalg.inv(camera.K)
    v, u = np.ogrid[:camera.height, :camera.width]
    dx, dy, dz = (a*u+b*v+c for a, b, c in matrix)
    valid = dz > 1e-8
    scale = np.divide(pose.altitude_m, dz, where=valid, out=np.zeros_like(dz))
    return origin[0]+scale*dx, origin[1]+scale*dy, valid


def surface(scene: Scene, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Only the designated straight section is a target. Junction overlap is unknown."""
    half, length = scene.width_m/2, scene.length_m
    straight = (x >= 0) & (x <= length) & (np.abs(y) <= half)
    mask = np.zeros(x.shape, np.uint8)
    if scene.kind == "curve_only":
        centre = scene.side*2*half*np.sin(x*5/length)
        mask[(x >= 0) & (np.abs(y-centre) <= half)] = 2
        return mask
    mask[straight] = 1
    if scene.kind in ("track", "campus", "junction"):
        # Beyond the designated endpoint the pavement bends away.
        offset = np.maximum(0., x-length)
        bend = np.abs(y-scene.side*offset**2/(8*half)) <= half
        mask[(x > length) & bend] = 2
    if scene.kind == "junction":
        branch = (np.abs(x-.53*length) <= .8*half) & (scene.side*y >= -half)
        mask[branch] = 2
        mask[branch & straight] = 255
    return mask


def render(camera: PinholeCamera, pose: CameraPose, scene: Scene, seed: int):
    """Render BGR and categorical labels separately at native pixel centres."""
    rng = np.random.default_rng(seed)
    x, y, valid = ground(camera, pose)
    mask = surface(scene, x, y)
    mask[~valid] = 0
    pavement = mask != 0
    half = scene.width_m/2
    image = np.empty((*mask.shape, 3), np.float32)
    image[:] = rng.uniform([42, 87, 55], [80, 144, 120])
    image[pavement] = ([55, 80, 167] if scene.kind == "track" else rng.uniform(65, 136))
    if scene.kind == "track":
        lane = scene.width_m/scene.lanes
        paint = np.abs((y+half+lane/2) % lane-lane/2) < .055
    elif scene.kind == "marked":
        paint = (np.abs(y) > half*.93) | ((np.abs(y) < .22) & (x % 10 < 5))
        paint |= (x < 5) & (np.abs(y) < half*.82) & (y % 1 < .5)
    else:
        paint = np.zeros_like(valid)
    image[paint & (mask == 1)] = 230
    # Low-frequency texture, soft transverse shadow and atmospheric distance fade.
    noise = rng.normal(0, 8, (14, 24)).astype(np.float32)
    image += cv2.resize(noise, (camera.width, camera.height), interpolation=cv2.INTER_CUBIC)[..., None]
    shadow = np.abs(x+.6*y-rng.uniform(0, scene.length_m))
    image *= (1-rng.uniform(.1, .4)*np.clip(5-shadow, 0, 1))[..., None]
    sky = np.array([220, 193, 160], np.float32)
    haze = np.clip(np.hypot(x, y)/800, 0, 1)[..., None]
    image += (sky-image)*haze
    image[~valid] = sky
    image *= rng.uniform(.78, 1.12)
    image += rng.normal(0, 3, image.shape)
    image = np.clip(image, 0, 255).astype(np.uint8)
    if rng.random() < .4:
        image = cv2.GaussianBlur(image, (3, 3), .85)
    return image, mask


def generate(output: Path, groups: int = 24, seed: int = 132, width: int = 640,
             height: int = 360, fov: float = 70.) -> dict:
    if groups < 1 or seed < 0 or min(width, height) < 32:
        raise ValueError("Invalid batch configuration")
    camera = PinholeCamera(width, height, fov)
    output.mkdir(parents=True, exist_ok=False)
    for name in ("images", "classes", "binary", "preview", "frames"):
        (output/name).mkdir()
    rows = []
    for group in range(groups):
        kind = KINDS[group % len(KINDS)]
        rng = np.random.default_rng([seed, group])
        lanes = int(rng.choice([4, 6, 8]))
        span = lanes*1.22 if kind == "track" else rng.uniform(5, 13)
        scene = Scene(kind, span, rng.uniform(65, 145), lanes, int(rng.choice([-1, 1])))
        family = f"synthetic-{seed}-{group}"
        for view, distance in enumerate((100., 38., 8., -6.)):
            pose = CameraPose(distance, rng.uniform(-.55, .55)*span,
                              max(distance, 0)*.085+rng.uniform(2, 5),
                              rng.uniform(-12, 12), rng.uniform(-8, 1), rng.uniform(-10, 10))
            appearance = int(rng.integers(2**32))
            image, mask = render(camera, pose, scene, appearance)
            index = len(rows)
            path = f"images/{index:06d}.png"
            checked_write(output/path, image)
            row = dict(id=index, dataset=kind, source=path, sha256=digest(output/path),
                       status="imported", training_ready=False, split="unsplit", family=family,
                       flags=["synthetic"], scene=asdict(scene), pose=asdict(pose),
                       appearance_seed=appearance, view=view)
            record_image(output, row, image, mask)
            rows.append(row)
    finish(output, rows, dict(version=1, seed=seed, width=width, height=height,
                              horizontal_fov_deg=fov, sources={k: {"kind": "synthetic"} for k in KINDS}))
    return verify_batch(output)


def verify_batch(output: Path) -> dict:
    counts = verify(output)
    for i, line in enumerate((output/"samples.jsonl").read_bytes().splitlines()):
        row = json.loads(line)
        path = output/"images"/f"{i:06d}.png"
        if (row["source"] != path.relative_to(output).as_posix() or digest(path) != row["sha256"]
                or cv2.imread(str(path)).shape != (row["height"], row["width"], 3)):
            raise ValueError("Synthetic image mismatch")
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--groups", type=int, default=24)
    parser.add_argument("--seed", type=int, default=132)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--fov", type=float, default=70.)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    print(verify_batch(args.output) if args.verify else generate(
        args.output, args.groups, args.seed, args.width, args.height, args.fov))
