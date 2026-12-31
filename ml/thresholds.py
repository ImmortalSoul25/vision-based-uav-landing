"""P.8. Score probability calibration and freeze a validation-only threshold."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ml.adapt import ROOT, checksum
from ml.infer_video import forward
from ml.segmentation import LandingDataset, manifest, network
from ml.train import loader


def calibration(p, y):
    """Ten equal-width bins on known pixels only, pooling over frames."""
    valid = y != 255
    p, y = p[valid], y[valid]
    if not len(p) or not np.isin(y, [0, 1]).all() or not (0 <= p.min() and p.max() <= 1):
        raise ValueError("Invalid calibration input")
    bins = np.minimum((p*10).astype(int), 9)
    counts = np.bincount(bins, minlength=10)
    predicted = np.bincount(bins, weights=p, minlength=10)
    observed = np.bincount(bins, weights=y, minlength=10)
    return dict(brier=float(np.mean((p-y)**2)), ece=float(abs(predicted-observed).sum()/len(y)),
                counts=counts.tolist(), predicted=predicted.tolist(), observed=observed.tolist())


def metrics(p, y, threshold):
    pred = (p > threshold) & (y != 255)
    target = y == 1
    tp = int((pred & target).sum())
    total, found = int(target.sum()), int(pred.sum())
    negatives = ~target.any((1, 2))
    return dict(threshold=threshold, tp=tp, fp=found-tp, fn=total-tp,
                iou=tp/max(1, total+found-tp), precision=tp/max(1, found), recall=tp/max(1, total),
                f05=5*tp/max(1, total+4*found), negatives=int(negatives.sum()),
                false_frames=int(pred[negatives].any((1, 2)).sum()))


def sweep(p, y, layouts):
    if p.shape != y.shape or len(p) != len(layouts) or not (y == 1).any():
        raise ValueError("Expected aligned validation frames with positives")
    result = calibration(p, y)
    scores = [metrics(p, y, t) for t in (.5, .6, .7, .8, .85, .9, .95, .975, .99)]
    eligible = [s for s in scores if s["recall"] >= .9*scores[0]["recall"]]
    best = max(eligible, key=lambda s: s["f05"])
    result.update(scores=scores, selected=best, layouts={})
    for name in sorted(set(layouts)):
        use = np.array(layouts) == name
        result["layouts"][name] = [metrics(p[use], y[use], t) for t in (.5, best["threshold"])]
    return result


def run(root: Path, device="xpu"):
    torch.set_num_threads(4)
    rows, pin = manifest(ROOT/"l_final", "validation")
    dataset = LandingDataset(ROOT/"k10", rows, (320, 180))
    batches = list(loader(dataset, 0, 8, False))
    y = np.concatenate([target.numpy().astype(np.uint8) for _, target, _ in batches])
    output = {}
    for mode in ("mixed", "control", "balanced"):
        folder = ROOT/"o1" if mode == "mixed" else root
        path = folder/(mode+".pt")
        sha = checksum(path)
        if sha != (folder/(mode+".sha256")).read_text():
            raise ValueError("Changed weights")
        model = network()
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu")["model"])
        model.eval().to(device)
        with torch.inference_mode():
            p = np.concatenate([forward(model, x, device) for x, _, _ in batches])
        result = sweep(p, y, [r["dataset"] for r in rows])
        output[mode] = dict(result, checkpoint=sha, validation=pin)
        print(mode, result["selected"], flush=True)
    (root/"thresholds.json").write_text(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--device", choices=["cpu", "xpu"], default="xpu")
    run(**vars(parser.parse_args()))
