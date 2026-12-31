"""N.1–4, N.8. Frozen synthetic baseline, no fitting or threshold optimization."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps
import torch
from torchvision.transforms.functional import normalize

from ml.benchmark import probe
from ml.segmentation import MEAN, STD, network, transform

BASELINE = "84764c29f6e4d7307fc48fd2baa7ee6f229e96eb69036e5526a97031778e371a"


def checksum(path):
    with path.open("rb") as f:
        h = sha256()
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def load_model(path: Path):
    if checksum(path) != BASELINE:
        raise ValueError("Expected frozen epoch 29 checkpoint")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (state["config"]["mode"] != "full" or state["config"]["size"] != [320, 180]
            or state["history"][-1]["epoch"] != 29):
        raise ValueError("Wrong configuration")
    model = network()
    model.load_state_dict(state["model"], strict=True)
    return model.eval()


def tensor(rgb):
    if rgb.shape[1:] != (180, 320, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected batches of RGB input")
    return normalize(torch.from_numpy(rgb.copy()).permute(0, 3, 1, 2).float()/255, MEAN, STD)


def forward(model, x, device):
    scores = model(x.to(device))["out"]
    p = (scores[:, 1]-scores[:, 0]).sigmoid().cpu().numpy()
    if not np.isfinite(p).all():
        raise ValueError("Invalid probabilities")
    return p


def benchmark(model, rgb, device, warmup=10):
    """Batch one, synced host return, with and without CPU normalization."""
    chip = probe(device)
    model.to(device)
    times, total, output = [], [], []
    with torch.inference_mode():
        for i in range(-warmup, len(rgb)):
            start = perf_counter()
            x = tensor(rgb[i % len(rgb)][None])
            ready = perf_counter()
            p = forward(model, x, device)
            done = perf_counter()
            if i >= 0:
                times.append(1000*(done-ready))
                total.append(1000*(done-start))
                output.append(p[0])
    return dict(chip=chip, samples=len(total), warmup=warmup,
                transfer_infer_return_ms=np.percentile(times, [50, 95]).tolist(),
                normalized_to_host_ms=np.percentile(total, [50, 95]).tolist(),
                mean_ms=float(np.mean(total)), fps=1000/np.mean(total)), np.stack(output)


def read_cache(root, entry):
    path = root/entry["clip"]/"rgb.npy"
    if checksum(path) != entry["rgb_hash"]:
        raise ValueError("Changed RGB cache")
    rgb = np.load(path, mmap_mode="r")
    if rgb.shape != (entry["frames"], 180, 320, 3) or rgb.dtype != np.uint8:
        raise ValueError("Invalid cached frame count or shape")
    return rgb


def stills(model, device, snapshot, data, output):
    """Predict currently reviewed road stills separately from video frames."""
    selected = {}
    for path in (data/"annotations/segmentation_v1").glob("*/00000000.json"):
        label = json.loads(path.read_bytes())
        if label["status"] == "reviewed":
            selected[label["sha256"]] = checksum(path)
    result = []
    for line in (snapshot/"samples.jsonl").read_bytes().splitlines():
        r = json.loads(line)
        if not r["dataset"].startswith("roads_") or r.get("sha256") not in selected:
            continue
        source = data/r["source"]
        if checksum(source) != r["sha256"]:
            raise ValueError("Changed road image")
        with Image.open(source) as raw:
            image = ImageOps.exif_transpose(raw).convert("RGB")
            x, _ = transform(image, Image.new("L", image.size), (320, 180))
        pred = forward(model, x[None], device)[0]
        file = output/f"still_{r['id']}.npy"
        np.save(file, pred)
        result.append(dict(id=r["id"], source=r["source"], sha256=r["sha256"],
                           label_sha=selected[r["sha256"]], prediction=checksum(file)))
    return result


def infer(inputs, output, checkpoint=Path("results/ml/m9/best.pt"), device="xpu", batch=8,
          snapshot=Path("results/ml/intake_j_roads"), data=Path("data/real"), candidate=None):
    if batch < 1:
        raise ValueError("Positive batch size required")
    torch.set_num_threads(4)
    model, identity = candidate if candidate is not None else (load_model(checkpoint), BASELINE)
    clips = json.loads((inputs/"clips.json").read_bytes())
    output.mkdir(parents=True, exist_ok=False)
    sample = []
    for entry in clips:
        rgb = read_cache(inputs, entry)
        sample.extend(rgb[np.linspace(0, len(rgb)-1, 8, dtype=int)])
    timing = {}
    timing["cpu"], cpu = benchmark(model, sample, "cpu")
    if device == "xpu":
        timing["xpu"], xpu = benchmark(model, sample, "xpu")
        timing.update(max_delta=float(np.abs(cpu-xpu).max()),
                      different_pixels=int(((cpu > .5) != (xpu > .5)).sum()))
    print(timing, flush=True)
    predictions = {}
    with torch.inference_mode():
        for entry in clips:
            rgb = read_cache(inputs, entry)
            path = output/(entry["clip"]+".npy")
            dest = np.lib.format.open_memmap(path, mode="w+", dtype="float32", shape=rgb.shape[:3])
            for i in range(0, len(rgb), batch):
                dest[i:i+batch] = forward(model, tensor(rgb[i:i+batch]), device)
            dest.flush()
            del dest
            predictions[entry["clip"]] = checksum(path)
            print(entry["clip"], len(rgb), flush=True)
        roads = stills(model, device, snapshot, data, output)
    report = dict(checkpoint=identity, inputs=checksum(inputs/"clips.json"), predictions=predictions,
                  timing=timing, stills=roads, batch=batch, device=device, torch=str(torch.__version__))
    (output/"inference.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=["cpu", "xpu"], default="xpu")
    parser.add_argument("--batch", type=int, default=8)
    infer(**vars(parser.parse_args()))
