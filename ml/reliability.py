"""13.2P. Matched continuation of O mixed, training data only."""
import argparse
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageDraw
import torch

from ml.adapt import Pilot, ROOT, augment, checksum, tracks
from ml.segmentation import LandingDataset, manifest, network
from ml.train import checkpoint, loader, run_epoch

START = "a51d5e05aec0dd16207d3013b49e8fb5b393840754c2482c2c716b03aa931e43"
# Visually inspected at 240 square. Outer track, including all lanes.
FULL = {
    3007: [(0, 233), (110, 128), (145, 126), (239, 154), (239, 239), (0, 239)],
    3058: [(0, 236), (110, 137), (128, 137), (239, 170), (239, 239), (0, 239)],
    3092: [(0, 207), (107, 107), (129, 106), (239, 133), (239, 239), (0, 239)],
    3113: [(0, 141), (153, 77), (188, 76), (233, 239), (0, 239)],
}
BENDS = (3017, 3027, 3033, 3034, 3037, 3041, 3051, 3060, 3083)


def supervision(folder):
    """Write separate draft labels. A bend without a straight target is negative."""
    weak = tracks(folder/"weak")
    data = ROOT/"intake_j_roads/samples.jsonl"
    records = {r["id"]: r for r in map(json.loads, data.read_bytes().splitlines())}
    groups, positives, negatives = [], [], []
    for key in (*FULL, *BENDS):
        r = records[key]
        source = Path("data/real")/r["source"]
        if (r["dataset"] != "athletic_tracks_01" or r["group_splits"] != ["train"]
                or r["split"] != "train" or checksum(source) != r["sha256"]):
            raise ValueError("Invalid track split or identity")
        with Image.open(source) as raw:
            image = raw.convert("RGB")
        mask = Image.new("L", (240, 240))
        if key in FULL:
            ImageDraw.Draw(mask).polygon(FULL[key], fill=1)
        mask = mask.resize(image.size, Image.Resampling.NEAREST)
        mask.save(folder/f"{key}.png")
        (positives if key in FULL else negatives).append((image, mask))
        groups.append(dict(id=key, group=r["group"], sha256=r["sha256"], draft=key in FULL))
    (folder/"sources.json").write_text(json.dumps(groups, indent=2))
    from ml.adapt import TRACKS
    return positives+[pair for k, pair in zip(TRACKS, weak) if k not in FULL], negatives


def occlude(image, mask, rng):
    """Synthetic foreground layer. Known aircraft pixels supersede ground labels."""
    w, h = image.size
    x, radius = int(w*rng.uniform(.38, .62)), int(w*rng.uniform(.045, .16))
    y = int(h*rng.uniform(.68, .93))
    layer = Image.new("L", image.size)
    draw = ImageDraw.Draw(layer)
    if rng.random() < .6:
        edge = int(h*rng.uniform(.73, .99))
        draw.polygon([(0, edge), (x, y+radius), (w, edge), (w, h), (0, h)], fill=255)
    draw.ellipse((x-radius, y, x+radius, y+2*radius), fill=255)
    draw.rectangle((x-radius, y+radius, x+radius, h+radius), fill=255)
    shade = rng.randint(90, 240)
    image, mask = image.copy(), mask.copy()
    image.paste((shade, shade, min(255, shade+12)), mask=layer)
    mask.paste(0, mask=layer)
    return image, mask


class Robust(Pilot):
    def __getitem__(self, i):
        rng = random.Random(f"P/{self.epoch}/{i}")
        pair = self.pairs[i]
        if i % 16 in (0, 1):
            pool = self.real[i % 16]
            pair = pool[(i//16+self.epoch) % len(pool)]
        if rng.random() < .45:
            pair = occlude(*pair, rng)
        return *augment(*pair, rng), i


def train(out: Path, rounds=4, device="xpu", archive=False):
    if rounds < 1:
        raise ValueError("Need at least one round")
    torch.set_num_threads(4)
    start = ROOT/"o1/mixed.pt"
    if checksum(start) != START:
        raise ValueError("Changed O checkpoint")
    out.mkdir(parents=True)
    real = supervision(out)
    sets = []
    for split in ("train", "validation"):
        rows, _ = manifest(ROOT/"l_final", split)
        ds = LandingDataset(ROOT/"k10", rows, (320, 180))
        ds.preload()
        sets.append(ds)
    data, val = sets
    neg = [r for r in data.rows if not r["pixels"]["1"]]
    if len(neg) != 576 or {r["dataset"] for r in neg} != {"fork", "curve_only", "parking"}:
        raise ValueError("Unexpected negative cohort")
    order = list(range(len(data)))
    random.Random(13216).shuffle(order)
    for mode, weight in (("control", 3.), ("balanced", 1.)):
        torch.manual_seed(13216)
        model = network()
        model.load_state_dict(torch.load(start, map_location="cpu", weights_only=True)["model"])
        model.to(device)
        opt = torch.optim.AdamW([dict(params=model.backbone.parameters(), lr=.00008),
                                 dict(params=model.classifier.parameters(), lr=.0004)])
        logs, best = [], -1
        for epoch in range(1, rounds+1):
            pairs = [data.cache[order[i % len(order)]] for i in range((epoch-1)*512, epoch*512)]
            fit = run_epoch(model, loader(Robust(pairs, real), epoch, 8, True), device, weight, opt)
            score = run_epoch(model, loader(val, epoch, 8, False), device, 3.)
            logs.append(dict(epoch=epoch, weight=weight, fit=fit, validation=score))
            if archive:
                path = out/f"{mode}_{epoch}.pt"
                checkpoint(path, dict(model=model.state_dict(), mode=mode, epoch=epoch))
                logs[-1]["sha256"] = checksum(path)
            if score["iou"] > best:
                best = score["iou"]
                checkpoint(out/(mode+".pt"), dict(model=model.state_dict(), mode=mode, epoch=epoch))
            print(mode, epoch, score["iou"], score["false_frames"], flush=True)
            (out/(mode+".json")).write_text(json.dumps(logs, indent=2))
        (out/(mode+".sha256")).write_text(checksum(out/(mode+".pt")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--device", default="xpu", choices=["cpu", "xpu"])
    parser.add_argument("--archive", action="store_true")
    train(**vars(parser.parse_args()))
