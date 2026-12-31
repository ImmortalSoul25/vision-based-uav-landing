"""13.2O. Matched-budget transfer pilot. Keep M and L immutable."""
import argparse
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import torch
from torch.utils.data import Dataset
from torchvision.models import mobilenet_v3_large

from ml.infer_video import checksum
from ml.segmentation import LandingDataset, manifest, network, transform
from ml.train import checkpoint, loader, run_epoch

ROOT = Path("results/ml")
WEIGHTS = "5c1a416349c4cf298f2a6a5e2600ed0ee55e604713578f5e74e6bc8bcaef7997"
# Visual review of full-track source overlays. Only lower straight portions.
TRACKS = (3007, 3015, 3058, 3092, 3099, 3111, 3113, 3114, 3126, 3151, 3195)


def partial(mask):
    """Use interior ground only. Separate confident exterior by a wide ignore band."""
    if not np.isin(mask, [1, 255]).all() or not (mask == 1).any():
        raise ValueError("Expected a positive-only track")
    fg = Image.fromarray(np.uint8(mask == 1)*255)
    labels = np.full(mask.shape, 255, np.uint8)
    labels[np.asarray(fg.filter(ImageFilter.MinFilter(9))) > 0] = 1
    labels[np.asarray(fg.filter(ImageFilter.MaxFilter(25))) == 0] = 0
    labels[:int(.62*len(labels))] = 255
    if not (labels == 1).any():
        raise ValueError("Missing straight foreground")
    return Image.fromarray(labels)


def tracks(out):
    intake = ROOT/"intake_j_roads"
    source = intake/"samples.jsonl"
    pin = json.loads((ROOT/"l_final/report.json").read_bytes())["real"]["samples.jsonl"]
    if checksum(source) != pin:
        raise ValueError("Intake changed")
    pairs, records = [], []
    out.mkdir()
    for line in source.read_bytes().splitlines():
        r = json.loads(line)
        if r["id"] not in TRACKS:
            continue
        image = Path("data/real")/r["source"]
        mask = intake/r["classes"]
        if (r["dataset"] != "athletic_tracks_01" or r["group_splits"] != ["train"]
                or r["split"] != "train" or r["flags"] or checksum(image) != r["sha256"]
                or checksum(mask) != r["mask_sha256"]):
            raise ValueError(f"Invalid pilot source {r['id']}")
        with Image.open(mask) as f:
            labels = partial(np.asarray(f))
        with Image.open(image) as f:
            pairs.append((f.convert("RGB"), labels))
        path = out/f"{r['id']}.png"
        labels.save(path)
        records.append(dict(id=r["id"], group=r["group"], source=r["source"],
                            mask=checksum(path), status="weak_partial"))
    if sorted(r["id"] for r in records) != list(TRACKS):
        raise ValueError("Missing track records")
    (out/"manifest.json").write_text(json.dumps(records, indent=2))
    return pairs


def augment(image, mask, rng):
    """Bottom-biased zoom changes apparent scale. Preserve mask IDs."""
    w, h = image.size
    scale = rng.uniform(.58, 1)
    x = rng.randint(0, w-int(w*scale))
    y = rng.randint(int((1-scale)*h*.7), h-int(h*scale))
    box = (x, y, x+int(w*scale), y+int(h*scale))
    image = ImageEnhance.Color(image.crop(box)).enhance(rng.uniform(.1, 1.4))
    if rng.random() < .3:
        image = image.filter(ImageFilter.GaussianBlur(rng.uniform(.3, 1.5)))
    return transform(image, mask.crop(box), (320, 180), rng)


class Pilot(Dataset):
    seed = 13215
    epoch = 0

    def __init__(self, pairs, real):
        self.pairs, self.real = pairs, real

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        rng = random.Random(f"{self.seed}/{self.epoch}/{i}")
        pair = self.pairs[i]
        if self.real and i % 16 == 0:
            pair = self.real[(i//16+self.epoch) % len(self.real)]
        return *augment(*pair, rng), i


def initialize(path):
    if checksum(path) != WEIGHTS:
        raise ValueError("Unexpected ImageNet weights")
    source = mobilenet_v3_large(weights=None)
    source.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    model = network()
    model.backbone.load_state_dict(source.features.state_dict(), strict=True)
    return model


def train(out, device="xpu", epochs=3):
    if epochs < 1:
        raise ValueError("Positive epochs required")
    torch.set_num_threads(4)
    out.mkdir(parents=True)
    real = tracks(out/"weak")
    data = []
    for split in ("train", "validation"):
        rows, _ = manifest(ROOT/"l_final", split)
        ds = LandingDataset(ROOT/"k10", rows, (320, 180))
        ds.preload()
        data.append(ds)
    train_set, val = data
    order = list(range(len(train_set)))
    random.Random(Pilot.seed).shuffle(order)
    for mode in ("transfer", "mixed"):
        torch.manual_seed(Pilot.seed)
        model = initialize(ROOT/"mobilenet_v3_large-5c1a4163.pth").to(device)
        opt = torch.optim.AdamW([dict(params=model.backbone.parameters(), lr=.00015),
                                 dict(params=model.classifier.parameters(), lr=.001)])
        best, logs = -1, []
        for epoch in range(1, epochs+1):
            indices = [order[i % len(order)] for i in range((epoch-1)*512, epoch*512)]
            ds = Pilot([train_set.cache[i] for i in indices], real if mode == "mixed" else [])
            fit = run_epoch(model, loader(ds, epoch, 8, True), device, 3., opt)
            score = run_epoch(model, loader(val, epoch, 8, False), device, 3.)
            logs.append(dict(epoch=epoch, fit=fit, validation=score))
            print(mode, epoch, fit["iou"], score["iou"], score["false_frames"], flush=True)
            if score["iou"] > best:
                best = score["iou"]
                checkpoint(out/(mode+".pt"), dict(model=model.state_dict(), epoch=epoch, mode=mode))
            (out/(mode+".json")).write_text(json.dumps(logs, indent=2))
        (out/(mode+".sha256")).write_text(checksum(out/(mode+".pt")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", choices=["cpu", "xpu"], default="xpu")
    parser.add_argument("--epochs", type=int, default=3)
    train(**vars(parser.parse_args()))
