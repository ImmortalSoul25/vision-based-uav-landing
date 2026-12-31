"""M.7–8: training engine and training-only memorization diagnostic."""
import argparse
import csv
import json
import math
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader
import torchvision
from torchvision.utils import save_image

from ml.benchmark import probe
from ml.segmentation import LandingDataset, MEAN, STD, Metrics, manifest, network, objective


def subset(rows, hard_negatives=False):
    """One large visible sample per positive layout and one per negative layout."""
    picks = {}
    for row in rows:
        if row["split"] != "train":
            raise ValueError("Diagnostic requires training images")
        key = row["dataset"]
        def rank(item):
            pixels = item["pixels"]
            return pixels["1"], pixels["2"] if hard_negatives else 0
        if key not in picks or rank(row) > rank(picks[key]):
            picks[key] = row
    chosen = list(picks.values())
    if not any(r["pixels"]["1"] for r in chosen) or not any(not r["pixels"]["1"] for r in chosen):
        raise ValueError("Need both positive and negative examples")
    return chosen


def loader(data, epoch, batch, shuffle):
    data.epoch = epoch
    generator = torch.Generator().manual_seed(data.seed+epoch)
    return DataLoader(data, batch_size=batch, shuffle=shuffle, generator=generator)


def run_epoch(model, batches, device, weight, optimizer=None, preview=None):
    """Use evaluation-mode batch statistics for all reported holdout predictions."""
    training = optimizer is not None
    model.train(training)
    metrics = Metrics()
    count, loss_sum = 0, 0.
    with torch.set_grad_enabled(training):
        for x, y, _ in batches:
            x, y = x.to(device), y.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(x)["out"]
            loss = objective(logits, y, weight)
            value = loss.item()
            if not math.isfinite(value):
                raise FloatingPointError("Non-finite loss")
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True,
                                               foreach=False)
                optimizer.step()
            metrics.update(logits, y)
            loss_sum += value*len(x)
            if preview and not count and not training:
                grid(x.cpu(), y.cpu(), logits.cpu(), preview)
            count += len(x)
    if not count:
        raise ValueError("Empty epoch")
    return dict(loss=loss_sum/count, **metrics.summary())


def grid(images, y, logits, path):
    """Rows of RGB, reference, probability, prediction. Grey is ignored."""
    rgb = images*torch.tensor(STD)[None, :, None, None]+torch.tensor(MEAN)[None, :, None, None]
    probability = logits.softmax(1)[:, 1]
    def panel(ids):
        return ids.float().masked_fill(y == 255, .35)[:, None].expand(-1, 3, -1, -1)
    tiles = torch.stack([rgb, panel(y), panel(probability), panel(probability > .5)], dim=1)
    save_image(tiles.flatten(0, 1), path, nrow=4, padding=3)


def checkpoint(path, state):
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def restore(path, model, optimizer, config):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["config"] != config:
        raise ValueError("Checkpoint configuration or data changed")
    model.load_state_dict(saved["model"])
    optimizer.load_state_dict(saved["optimizer"])
    torch.set_rng_state(saved["rng"])
    if "xpu_rng" in saved:
        torch.xpu.set_rng_state(saved["xpu_rng"])
    return saved["history"]


def train(output, device="xpu", mode="overfit", epochs=100, batch=8, lr=.002,
          weight=3., width=256, height=144, seed=13213, resume=False, interval=10,
          release=Path("results/ml/l_final"), root=Path("results/ml/k10"), fast_bn=False,
          hard_negatives=False, cache=False):
    if (min(interval, epochs) < 1 or min(width, height) < 64 or batch < 2 or seed < 0
            or not math.isfinite(lr) or lr <= 0 or mode not in ("overfit", "smoke", "full")
            or not math.isfinite(weight) or weight <= 0):
        raise ValueError("Invalid training settings")
    if (fast_bn or hard_negatives) and mode != "overfit":
        raise ValueError("Diagnostic flags require overfit mode")
    torch.set_num_threads(4)
    name = probe(device)
    torch.manual_seed(seed)
    rows, key = manifest(release, "train")
    valkey = None
    if mode == "overfit":
        rows = subset(rows, hard_negatives)
        evaluation = rows
    else:
        evaluation, valkey = manifest(release, "validation")
        if {r["group"] for r in rows} & {r["group"] for r in evaluation}:
            raise ValueError("Overlapping train and validation groups")
        if mode == "smoke":
            def spread(items):
                return [items[i*len(items)//(2*batch)] for i in range(2*batch)]
            rows, evaluation = spread(rows), spread(evaluation)
    config = dict(mode=mode, device=device, hardware=name, torch=str(torch.__version__),
                  torchvision=str(torchvision.__version__), lr=lr, batch=batch, size=[width, height],
                  weight=weight, seed=seed, train=key, validation=valkey,
                  ids=[r["id"] for r in rows], eval_ids=[r["id"] for r in evaluation])
    data = LandingDataset(root, rows, (width, height), seed, augment=mode != "overfit")
    check = LandingDataset(root, evaluation, data.size, seed)
    if cache:
        data.preload()
        check.preload()
        print("Cached verified pairs", len(data), len(check), flush=True)
    model = network().to(device)
    if hard_negatives:
        config["hard_negatives"] = True
    if fast_bn:
        config["bn_momentum"] = .1
        for layer in model.modules():
            if isinstance(layer, torch.nn.BatchNorm2d):
                layer.momentum = .1
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, foreach=False)
    if resume:
        history = restore(output/"last.pt", model, optimizer, config)
        if epochs <= history[-1]["epoch"]:
            raise ValueError("Increase the total epoch count to resume")
    else:
        output.mkdir(parents=True, exist_ok=False)
        (output/"config.json").write_text(json.dumps(config, indent=2))
        history = []
    def evaluate(epoch):
        return run_epoch(model, loader(check, epoch, batch, False), device, weight,
                         preview=output/f"epoch_{epoch:04}.png")
    if not history:
        baseline = evaluate(0)
        (output/"initial.json").write_text(json.dumps(baseline, indent=2))
        print(name, mode, len(rows), "initial", baseline, flush=True)
    best = max((r["eval_iou"] for r in history if r["eval_iou"] is not None), default=-1)
    start = history[-1]["epoch"]+1 if history else 1
    for epoch in range(start, epochs+1):
        tick = time.perf_counter()
        result = run_epoch(model, loader(data, epoch, batch, mode != "overfit"), device,
                           weight, optimizer)
        elapsed = time.perf_counter()-tick
        if epoch % interval and epoch != epochs and mode == "overfit":
            continue
        score = evaluate(epoch)
        entry = dict(epoch=epoch, seconds=elapsed, **{f"train_{k}": v for k, v in result.items()},
                     **{f"eval_{k}": v for k, v in score.items()})
        history.append(entry)
        state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), config=config,
                     history=history, rng=torch.get_rng_state())
        if device == "xpu":
            state["xpu_rng"] = torch.xpu.get_rng_state()
        if score["iou"] is not None and score["iou"] > best:
            best = score["iou"]
            checkpoint(output/"best.pt", state)
        checkpoint(output/"last.pt", state)
        with (output/"history.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(entry))
            writer.writeheader()
            writer.writerows(history)
        print(epoch, "train", result["loss"], result["iou"], "eval", score["loss"],
              score["iou"], "negative errors", score["false_frames"], flush=True)
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "xpu"], default="xpu")
    parser.add_argument("--mode", choices=["overfit", "smoke", "full"], default="overfit")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--cache", action="store_true")
    parser.add_argument("--fast-bn", action="store_true")
    parser.add_argument("--hard-negatives", action="store_true")
    for key, default in dict(epochs=100, batch=8, lr=.002, weight=3., width=256,
                             height=144, seed=13213, interval=10).items():
        parser.add_argument("--"+key, type=type(default), default=default)
    train(**vars(parser.parse_args()))
