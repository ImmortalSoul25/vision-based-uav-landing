"""Q.9. Batch-one serial neural cost, from resized RGB through two host maps."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ml.adapt import ROOT
from ml.infer_video import checksum, forward, read_cache, tensor
from ml.segmentation import network


def benchmark(out: Path, device="xpu"):
    torch.set_num_threads(4)
    settings = json.loads((ROOT/"p1/thresholds.json").read_bytes())
    models = []
    for mode, folder in (("mixed", "o1"), ("control", "p1")):
        path = ROOT/folder/(mode+".pt")
        if checksum(path) != settings[mode]["checkpoint"]:
            raise ValueError("Unexpected weights")
        model = network()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
        models.append(model.eval().to(device))
    sample = []
    for entry in json.loads((ROOT/"n_inputs/clips.json").read_bytes()):
        rgb = read_cache(ROOT/"n_inputs", entry)
        sample.extend(rgb[np.linspace(0, len(rgb)-1, 8, dtype=int)])
    times = []
    with torch.inference_mode():
        for i in range(-10, len(sample)):
            start = perf_counter()
            x = tensor(sample[i][None]).to(device)
            for model in models:
                forward(model, x, device)
            if i >= 0:
                times.append(1000*(perf_counter()-start))
    result = dict(device=device, samples=len(times), median_ms=float(np.median(times)),
                  p95_ms=float(np.percentile(times, 95)), mean_ms=float(np.mean(times)))
    print(result)
    (out/f"pair_{device}.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", choices=["cpu", "xpu"], default="xpu")
    benchmark(**vars(parser.parse_args()))
