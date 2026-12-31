"""Check the offline ML environment and exercise the complete train/validation loaders."""
import argparse
import json
import platform
from pathlib import Path

import numpy as np
import PIL
import torch
import torchvision

from ml.benchmark import probe
from ml.segmentation import LandingDataset, manifest, network


def inspect(device="xpu", release=Path("results/ml/l_final"), root=Path("results/ml/k10")):
    torch.set_num_threads(4)
    model = network()
    result = dict(python=platform.python_version(), torch=str(torch.__version__),
                  torchvision=str(torchvision.__version__), numpy=np.__version__, pillow=PIL.__version__,
                  device=probe(device), parameters=sum(p.numel() for p in model.parameters()),
                  batchnorm_momentum=sorted({m.momentum for m in model.modules()
                                             if isinstance(m, torch.nn.BatchNorm2d)}))
    train, train_id = manifest(release, "train")
    val, val_id = manifest(release, "validation")
    for field in ("id", "family", "group", "sequence", "sha256"):
        if {r[field] for r in train} & {r[field] for r in val}:
            raise ValueError(f"Partition overlap in {field}")
    for name, rows, key in (("train", train, train_id), ("validation", val, val_id)):
        data = LandingDataset(root, rows, (320, 180), seed=13213, augment=name=="train")
        positives = lost = known = pixels = 0
        for i, row in enumerate(rows):
            x, y, _ = data[i]
            if not torch.isfinite(x).all() or x.shape != (3, 180, 320) or y.shape != (180, 320):
                raise ValueError(f"Invalid transformed sample {row['id']}")
            target = int((y == 1).sum())
            pixels += target
            known += int((y != 255).sum())
            positives += int(target > 0)
            lost += int(target == 0 and row["pixels"]["1"] > 0)
        result[name] = dict(images=len(rows), manifest=key, positives=positives,
                            vanished_targets=lost, foreground_pct=100*pixels/known)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["xpu", "cpu"], default="xpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = inspect(args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report))
