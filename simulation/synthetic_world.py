"""K.2–K.6 and K.8. Procedural world geometry, appearance and camera effects."""
from dataclasses import dataclass

import cv2
import numpy as np

from camera.camera_model import PinholeCamera
from camera.onboard_camera import CameraPose
from simulation.synthetic_dataset import KINDS, Scene, ground, surface

LAYOUTS = KINDS + ("parking", "fork")
WEATHER = ("clear", "overcast", "haze", "dusk")
NEGATIVES = ("curve_only", "parking", "fork")


@dataclass(frozen=True)
class World:
    scene: Scene
    layout: str
    weather: str
    material: str
    seed: int
    k1: float

    def __post_init__(self):
        if (self.layout not in LAYOUTS or self.weather not in WEATHER or self.seed < 0
                or self.material not in ("asphalt", "concrete", "rubber")
                or not -.15 <= self.k1 <= .15):
            raise ValueError("Invalid world parameters")


def layout(world: World, x: np.ndarray, y: np.ndarray):
    """Metres forward and right. Shoulders and branching pavement are distinct."""
    s = world.scene
    half = s.width_m/2
    mask = surface(s, x, y)
    if world.layout == "parking":
        mask[:] = 0
        mask[(x > 0) & (x < s.length_m*.65) & (np.abs(y) < 3*half)] = 2
    elif world.layout == "fork":
        delta = np.maximum(x-10, 0)*.4
        mask[:] = 0
        mask[(x >= 0) & (np.abs(np.abs(y)-delta) <= .72*half)] = 2
    elif world.layout in ("campus", "junction"):
        edge = half*(1+.055*np.sin(.28*x+s.side)+.025*np.sin(.71*x))
        span = (x >= 0) & (x <= s.length_m)
        free = span & ((mask == 0) | (mask == 1))
        mask[free] = 0
        mask[free & (np.abs(y) <= edge+.6)] = 2
        mask[free & (np.abs(y) <= edge)] = 1
        if world.layout == "junction":
            # The branch also overlaps the irregular roadside margin.
            mask[(np.abs(x-.53*s.length_m) <= .8*half) & (np.abs(y) <= edge)] = 255
    elif world.layout == "marked":
        # Parallel taxiway and connector outside the designated runway.
        side = s.side*y
        mask[((side > 2*half) & (side < 3*half) & (x > 0) & (x < s.length_m))
             | ((side > half) & (side < 3*half) & (np.abs(x-.7*s.length_m) < 2))] = 2
    return mask


def texture(rng, size=512):
    """Periodic multi-scale field sampled in world coordinates, shared across views."""
    field = np.zeros((size, size), np.float32)
    for n, scale in ((8, 12), (32, 7), (128, 7), (size, 12)):
        layer = rng.normal(0, scale, (n, n)).astype(np.float32)
        field += cv2.resize(layer, (size, size), interpolation=cv2.INTER_CUBIC)
    return field


def distort(image, mask, maps):
    """Use the same inverse lens map. Undefined rays must not become background."""
    rgb = cv2.remap(image, *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    ids = cv2.remap(mask, *maps, cv2.INTER_NEAREST, borderValue=255)
    return rgb, ids


class Renderer:
    """One persistent flat site and a moving camera. All colours use OpenCV BGR."""

    def __init__(self, camera: PinholeCamera, world: World):
        self.camera, self.world = camera, world
        rng = np.random.default_rng(world.seed)
        self.field = texture(rng)
        self.grass = rng.uniform([35, 82, 50], [85, 155, 131])
        self.road = {"rubber": [49, 72, 166], "asphalt": [86, 87, 89],
                     "concrete": [140, 147, 152]}[world.material] + rng.uniform(-20, 22, 3)
        self.sun = rng.uniform(-.8, .8)
        self.exposure = rng.uniform(.82, 1.12)
        self.contrast = rng.uniform(1.08, 1.52)
        self.objects = []
        for i in range(38):
            kind = "building" if i % 6 == 0 else "tree"
            height = rng.uniform(3, 12)
            offset = rng.uniform(13, 48) if kind == "building" else rng.uniform(4, 32)
            side = (-1)**i*(world.scene.width_m/2+offset)
            self.objects.append((rng.uniform(-6, 156), side, height, kind))
        if world.seed % 3 == 0 or world.layout == "parking":
            self.objects.append((rng.uniform(9, 39), rng.uniform(-1, 1), 1.65, "vehicle"))
        self.objects.sort(reverse=True)
        v, u = np.indices((camera.height, camera.width), dtype=np.float32)
        pixels = np.stack([u, v], axis=-1).reshape(-1, 1, 2)
        self.maps = (cv2.undistortPoints(pixels, camera.K, np.array([world.k1, 0., 0., 0.]),
                                        P=camera.K).reshape(*v.shape, 2), None)
        self.vignette = 1-.23*((u/camera.width-.5)**2+(v/camera.height-.5)**2)

    def objects_in_view(self, image, mask, pose, distance):
        """Projected tree silhouettes and solid boxes, painted far to near."""
        camera = self.camera
        origin = [-pose.distance_m, pose.cross_track_m, -pose.altitude_m]
        projection = camera.projection_matrix(origin, pose.roll_deg, pose.pitch_deg, pose.yaw_deg)
        for x, y, h, kind in self.objects:
            if x-origin[0] < 3:
                continue
            def project(points):
                rays = np.asarray(points)@projection[:, :3].T+projection[:, 3]
                if np.min(rays[:, 2]) < .25:
                    return None
                return np.rint(rays[:, :2]/rays[:, 2:]).astype(np.int32)

            def paint(points, color):
                if points is not None:
                    cv2.fillConvexPoly(image, points, color)
                    cv2.fillConvexPoly(mask, points, 255)
                    cv2.fillConvexPoly(distance, points, float(np.hypot(x-origin[0], y-origin[1])))

            if kind == "tree":
                paint(project([(x, y+b*h, -a*h) for a, b in
                               [(0, -.024), (.55, -.024), (.55, .024), (0, .024)]]), (36, 53, 70))
                for a, b, radius, color in ((.6, 0, .3, (27, 65, 40)), (.78, .04, .23, (41, 89, 55)),
                                             (.66, -.12, .17, (48, 100, 64))):
                    pts = project([(x, y+h*(b+radius*np.sin(t)), -h*(a+radius*np.cos(t)))
                                   for t in np.arange(0, 6.28, .52)])
                    paint(pts, color)
            else:
                car = kind == "vehicle"
                length, width = (4., 1.9) if car else (9., 12.)
                pts = project([(x+i*length, y+j*width, z) for z in (0, -h)
                               for i, j in ((0, -.5), (0, .5), (1, .5), (1, -.5))])
                if pts is None:
                    continue
                paint(cv2.convexHull(pts), (52, 55, 132) if car else (124, 132, 146))
                paint(pts[[0, 1, 5, 4]], (66, 70, 177) if car else (165, 177, 184))
                if pose.altitude_m > h:
                    paint(pts[4:], (92, 88, 99))
                if not car:
                    for floor in np.arange(1.4, h-.7, 3.):
                        for column in (-4., -1., 2.):
                            paint(project([(x, y+column+b, -floor-a) for a, b in
                                           [(0, 0), (0, 1.6), (1.1, 1.6), (1.1, 0)]]), (91, 78, 63))
                if car:
                    paint(project([(x, y+b, -a) for a, b in
                                   [(.82, -.8), (.82, .8), (1.44, .8), (1.44, -.8)]]), (55, 48, 40))

    def render(self, pose: CameraPose, frame: int, blur_px: int):
        world, s = self.world, self.world.scene
        rng = np.random.default_rng([world.seed, frame])
        x, y, valid = ground(self.camera, pose)
        x, y = x.astype(np.float32), y.astype(np.float32)
        mask = layout(world, x, y)
        mask[~valid] = 0
        pavement = mask != 0
        field = cv2.remap(self.field, x*9, y*9, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        image = np.empty((*mask.shape, 3), np.float32)
        image[:] = self.grass
        image[pavement] = self.road
        grain = cv2.remap(self.field, y*41, x*41, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        image += ((field+.55*grain)*np.where(pavement, .6, 1.25))[..., None]
        if world.material == "concrete":
            image[pavement & ((x % 5 < .06) | (y % 3 < .04))] *= .72
        half = s.width_m/2
        if world.layout == "track":
            lane = s.width_m/s.lanes
            paint = ((y+half+.055) % lane < .11) | (x < .15)
        elif world.layout == "marked":
            paint = ((np.abs(y) > half*.93) | ((np.abs(y) < .22) & (x % 10 < 5))
                     | ((x < 5) & (np.abs(y) < half*.82) & (y % 1 < .5)))
        else:
            paint = np.zeros_like(valid)
        image[paint & (mask == 1)] = 226
        if world.layout == "parking":
            image[pavement & (x % 3 < .14) & (abs(y) > 3)] = 222
        if world.layout in ("campus", "junction") and world.seed % 2:
            image[(mask == 1) & (abs(y) < .09) & (x % 6 < 3)] = (64, 191, 218)
        sky = np.array([226, 189, 145] if world.weather == "clear" else [195, 191, 184], np.float32)
        cloud = cv2.resize(self.field[:24, :48], mask.shape[::-1], interpolation=cv2.INTER_CUBIC)
        image[~valid] = sky + np.clip(cloud[~valid, None], -8, 29)
        if world.weather in ("clear", "dusk"):
            shadow = np.clip(3-abs((x+self.sun*y+.06*field) % 25-12), 0, 1)
            image *= (1-.38*shadow*valid)[..., None]
        target = mask == 1
        distance = np.hypot(x+pose.distance_m, y-pose.cross_track_m)
        self.objects_in_view(image, mask, pose, distance)
        hidden = int(np.count_nonzero(target & (mask == 255)))
        # Sky rays have no ground intersection. Use a bounded fade at the horizon.
        fog = 1-np.exp(-distance/(95 if world.weather == "haze" else 720))
        image += (sky-image)*fog[..., None]
        image = (image-115)*self.contrast+122
        gain = self.exposure*(.59 if world.weather == "dusk" else 1.)
        image *= (gain*self.vignette*rng.uniform(.97, 1.03))[..., None]
        image, mask = distort(image, mask, self.maps)
        if blur_px > 1:
            kernel = np.zeros((blur_px, blur_px), np.float32)
            cv2.line(kernel, (0, blur_px//2), (blur_px-1, int(rng.integers(blur_px))), 1.)
            image = cv2.filter2D(image, -1, kernel/kernel.sum())
        image += rng.normal(0, 3 if world.weather != "dusk" else 7, image.shape)
        return np.clip(image, 0, 255).astype(np.uint8), mask, hidden
