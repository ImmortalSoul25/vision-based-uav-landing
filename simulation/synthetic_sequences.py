"""K.7–K.10 Generate seeded offline sequences and validate saved artifacts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import json
from pathlib import Path
import shutil

import cv2
import numpy as np

from camera.camera_model import PinholeCamera
from camera.onboard_camera import aircraft_to_camera_pose
from dynamics.aircraft_state import AircraftCommand, AircraftState
from dynamics.fixed_wing import FixedWingAircraft
from dynamics.wind import WindProfile
from real_video.dataset import digest
from real_video.dataset_review import finish
from real_video.prepare_dataset import checked_write, record_image
from simulation.synthetic_dataset import KINDS, Scene, verify_batch
from simulation.synthetic_world import LAYOUTS, NEGATIVES, WEATHER, Renderer, World


def sequence(seed: int, group: int, frames: int):
    """Sample a 6 s open-loop simulation at evenly spaced times, RK4 at <=50 ms."""
    if frames < 2:
        raise ValueError("Need two or more frames per sequence")
    rng = np.random.default_rng([seed, group])
    name = LAYOUTS[group % len(LAYOUTS)]
    lanes = int(rng.choice([4, 6, 8]))
    span = lanes*1.22 if name == "track" else rng.uniform(5, 14)
    scene = Scene(name if name in KINDS else "curve_only", span, rng.uniform(65, 150),
                  lanes, int(rng.choice([-1, 1])))
    world = World(scene, name, WEATHER[(group//len(LAYOUTS)+group) % len(WEATHER)],
                  "rubber" if name == "track" else str(rng.choice(["asphalt", "concrete"])),
                  int(rng.integers(2**32)), rng.uniform(-.09, .06))
    wind = WindProfile(knots=tuple((float(t), *rng.uniform(-2, 2, 2)) for t in (0, 2, 4, 6)))
    state = AircraftState(distance_m=rng.uniform(74, 100), cross_track_m=rng.uniform(-5, 5),
                          altitude_m=rng.uniform(10, 14), gamma_rad=np.radians(-4.),
                          roll_rad=np.radians(rng.uniform(-9, 9)), yaw_rad=np.radians(rng.uniform(-6, 6)))
    plane = FixedWingAircraft(state, wind=wind)
    phase = rng.uniform(0, 2*np.pi)
    mount = rng.uniform(-7, -1)
    dt = 6/(frames-1)
    substeps = int(np.ceil(dt/.05))
    for i in range(frames):
        if i:
            for _ in range(substeps):
                roll = 4*np.sin(plane.time*1.5+phase)
                plane.step(AircraftCommand(15, roll, -4.), dt/substeps)
        base = aircraft_to_camera_pose(plane.state)
        jitter = rng.normal(0, .17, 3)
        pose = replace(base, pitch_deg=base.pitch_deg+mount+jitter[0],
                       roll_deg=base.roll_deg+jitter[1], yaw_deg=base.yaw_deg+jitter[2])
        yield world, pose, dict(time_s=i*dt, wind_mps=wind.at(i*dt), mount_pitch_deg=mount,
                                state=asdict(plane.state), jitter_deg=jitter.tolist(),
                                blur_px=int(rng.choice([1, 1, 3, 5])))


def generate(output: Path, groups=128, frames=16, seed=13210, width=384, height=216,
             fov=70., workers=4):
    if (min(groups, workers) < 1 or frames < 2 or seed < 0 or min(width, height) < 64
            or not 35 <= fov <= 95):
        raise ValueError("Invalid batch settings")
    camera = PinholeCamera(width, height, fov)
    output.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output.parent).free < groups*frames*(width*height*6+250000):
        raise OSError("Insufficient free space for estimated batch")
    output.mkdir(exist_ok=False)
    for sub in ("images", "classes", "binary", "frames", "preview"):
        (output/sub).mkdir()

    def run(group):
        family = f"k2-{seed}-{group}"
        rows = []
        for i, (world, pose, info) in enumerate(sequence(seed, group, frames)):
            if i == 0:
                renderer = Renderer(camera, world)
            image, mask, hidden = renderer.render(pose, i, info["blur_px"])
            index = group*frames+i
            path = f"images/{index:06d}.png"
            checked_write(output/path, image)
            flags = ["synthetic", world.weather, world.material]
            if hidden:
                flags.append("occluded")
            if world.layout in NEGATIVES:
                flags.append("negative")
            elif not np.any(mask == 1):
                flags.append("target_out_of_view")
            row = dict(id=index, dataset=world.layout, source=path, sha256=digest(output/path),
                       family=family, sequence=family, split="unsplit", training_ready=False,
                       status="imported", flags=flags, frame=i, pose=asdict(pose),
                       world=asdict(world), hidden_before_distortion=hidden, **info)
            record_image(output, row, image, mask)
            rows.append(row)
        return rows

    rows = []
    with ThreadPoolExecutor(workers) as pool:
        for j, batch in enumerate(pool.map(run, range(groups)), 1):
            rows.extend(batch)
            if j % 16 == 0:
                print(j, "sequences", flush=True)
    finish(output, rows, dict(version=2, seed=seed, width=width, height=height,
          horizontal_fov_deg=fov, sequences=groups, frames_per_sequence=frames,
          sources={k: {"kind": "synthetic"} for k in LAYOUTS}))
    return verify_sequences(output)


def verify_sequences(output: Path):
    counts = verify_batch(output)
    reg = json.loads((output/"registry.json").read_bytes())
    n = reg["frames_per_sequence"]
    if reg["sequences"]*n != reg["rows"] or len(list((output/"images").iterdir())) != reg["rows"]:
        raise ValueError("Unexpected sequence length or image count")
    for i, line in enumerate((output/"samples.jsonl").read_bytes().splitlines()):
        row = json.loads(line)
        if (row["frame"] != i % n or row["family"] != f"k2-{reg['seed']}-{i//n}"
                or row["sequence"] != row["family"] or row["split"] != "unsplit"
                or row["time_s"] != (i % n)*(6/(n-1))
                or (row["dataset"] in NEGATIVES and row["pixels"]["1"])):
            raise ValueError(f"Invalid sequence or target at {i}")
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--groups", type=int, default=128)
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--seed", type=int, default=13210)
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("--height", type=int, default=216)
    parser.add_argument("--fov", type=float, default=70.)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify", action="store_true")
    args = vars(parser.parse_args())
    cv2.setNumThreads(1)
    print(verify_sequences(args["output"]) if args.pop("verify") else generate(**args))
