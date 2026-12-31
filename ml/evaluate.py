"""M.10. Reload the best and final full-run checkpoints on frozen validation only."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from ml.segmentation import LandingDataset, MEAN, STD, Metrics, manifest, network
from ml.train import loader


def geometry(predicted, labels):
    """Pixel residuals on single, uncropped spans bounded by known background."""
    def edges(region):
        width = region.shape[1]
        left = region.argmax(1)
        right = width-1-region[:, ::-1].argmax(1)
        rows = np.arange(len(left))
        good = ((right > left) & (left > 0) & (right < width-1)
                & (region.sum(1) == right-left+1)
                & (labels[rows, left-1] != 255)
                & (labels[rows, np.minimum(right+1, width-1)] != 255))
        return np.stack((left, right), axis=1), good

    truth, available = edges(labels == 1)
    estimate, detected = edges(predicted & (labels != 255))
    delta = (estimate-truth)[available & detected]
    return dict(target_rows=int(available.sum()), shared_rows=len(delta),
                edge_error_sum=float(np.abs(delta).sum()/2),
                center_error_sum=float(np.abs(delta.mean(axis=1)).sum()))


def measure(row, pred, labels):
    """Use the same strict positive threshold and ignored region as training."""
    valid = labels != 255
    target = labels == 1
    tp = int((pred & target).sum())
    fp = int((pred & (labels == 0)).sum())
    fn = int(target.sum())-tp
    tn = int(valid.sum())-tp-fp-fn
    if not valid.any() or (target.any() != bool(row["pixels"]["1"])):
        raise ValueError("Empty supervision or target vanished during validation")
    return dict(id=row["id"], family=row["family"], frame=row["frame"],
                dataset=row["dataset"], weather=row["weather"], material=row["material"],
                scale=row["scale"], occluded="occluded" in row["flags"],
                cropped=row["touches_border"], tp=tp, fp=fp, fn=fn, tn=tn,
                neg=int(not target.any()), false_frames=int(not target.any() and fp > 0),
                extra_pct_image=100*fp/labels.size,
                iou=tp/(tp+fp+fn) if tp+fp+fn else None,
                **geometry(pred, labels))


def summary(items):
    if not items:
        raise ValueError("No frames")
    m = Metrics()
    for key in vars(m):
        setattr(m, key, sum(r[key] for r in items))
    metrics = m.summary()
    pos = [r["iou"] for r in items if not r["neg"]]
    extras = [r["extra_pct_image"] for r in items if r["neg"]]
    rows = sum(r["target_rows"] for r in items)
    shared = sum(r["shared_rows"] for r in items)
    return dict(metrics, images=len(items), sequences=len({r["family"] for r in items}),
                mean_positive_iou=float(np.mean(pos)) if pos else None,
                zero_overlap=sum(i == 0 for i in pos), positive_frames=len(pos),
                negative_median_pct=float(np.median(extras)) if extras else None,
                negative_max_pct=max(extras, default=None),
                negative_ge_1pct=sum(x >= 1. for x in extras),
                target_rows=rows, shared_rows=shared, coverage=shared/rows if rows else None,
                edge_mae_px=sum(r["edge_error_sum"] for r in items)/shared if shared else None,
                center_mae_px=sum(r["center_error_sum"] for r in items)/shared if shared else None)


def breakdown(items):
    for field in ("dataset", "scale", "weather", "material", "family", "occluded", "cropped", "frame"):
        groups = defaultdict(list)
        for item in items:
            groups[item[field]].append(item)
        for value, group in sorted(groups.items()):
            yield dict(field=field, value=value, **summary(group))


def table(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def panels(x, gt, pred):
    """Raw RGB, target overlay, predicted overlay, known-pixel errors."""
    image = np.uint8(np.clip((x.transpose(1, 2, 0)*STD+MEAN)*255, 0, 255))
    truth = gt == 1
    def tint(region):
        copy = image.copy()
        copy[region] = .45*image[region]+np.array([20, 135, 72])
        return copy
    errors = np.uint8(.38*image)
    errors[truth & pred] = [42, 172, 127]
    errors[(gt == 0) & pred] = [255, 100, 68]
    errors[truth & ~pred] = [81, 171, 255]
    errors[gt == 255] = [90, 87, 100]
    return Image.fromarray(np.hstack((image, tint(truth), tint(pred), errors)))


def sheet(folder, items, tiles):
    """One middle-ranked example and one worst case per layout in separate sheets."""
    layouts = defaultdict(list)
    for r in items:
        layouts[r["dataset"]].append(r)
    w, h = tiles[items[0]["id"]].size
    for filename, worst in (("typical", False), ("failures", True)):
        page = Image.new("RGB", (w, (h+28)*len(layouts)+25), "#101925")
        pen = ImageDraw.Draw(page)
        for j, title in enumerate(("Input", "Reference", "Prediction", "Green hit / red extra / blue missed")):
            pen.text((j*w//4+6, 5), title, fill="white")
        for j, (name, group) in enumerate(sorted(layouts.items())):
            group.sort(key=lambda r: -r["fp"] if r["neg"] else r["iou"])
            r = group[0 if worst else len(group)//2]
            y = 25+j*(h+28)
            score = f"extra pixels {r['fp']}" if r["neg"] else f"IoU {r['iou']:.3f}"
            pen.text((6, y+5), f"{name}    {r['weather']}    #{r['id']}    {score}", fill="#96d8ee")
            page.paste(tiles[r["id"]], (0, y+26))
        page.save(folder/f"{filename}.jpg", quality=92)


def select(history):
    """The training engine saves the first occurrence of the largest validation IoU."""
    usable = [r for r in history if r["eval_iou"] is not None and np.isfinite(r["eval_iou"])]
    if not usable:
        raise ValueError("No usable validation IoU")
    return max(usable, key=lambda r: r["eval_iou"])["epoch"]


@torch.no_grad()
def evaluate(folder: Path, output: Path, device="cpu",
             root=Path("results/ml/k10"), release=Path("results/ml/l_final")):
    torch.set_num_threads(4)
    cfg = json.loads((folder/"config.json").read_bytes())
    if cfg["mode"] != "full":
        raise ValueError("M.10 requires a full training run")
    val, key = manifest(release, "validation")
    train, train_key = manifest(release, "train")
    if (cfg["validation"] != key or cfg["train"] != train_key
            or cfg["eval_ids"] != [r["id"] for r in val] or cfg["ids"] != [r["id"] for r in train]
            or {r["family"] for r in train} & {r["family"] for r in val}):
        raise ValueError("Checkpoint/release mismatch")
    data = LandingDataset(root, val, tuple(cfg["size"]))
    data.preload()
    index = {r["id"]: r for r in val}
    model = network().to(device).eval()
    output.mkdir(parents=True, exist_ok=False)
    results = {}
    for which in ("last", "best"):
        path = folder/f"{which}.pt"
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["config"] != cfg:
            raise ValueError("Different training configuration")
        if which == "last":
            history = saved["history"]
            if [h["epoch"] for h in history] != list(range(1, len(history)+1)):
                raise ValueError("Incomplete history")
        elif saved["history"] != history[:select(history)]:
            raise ValueError("Best checkpoint differs from selection rule")
        model.load_state_dict(saved["model"])
        items, tiles = [], {}
        for x, y, ids in loader(data, 0, cfg["batch"], False):
            out = model(x.to(device))["out"].cpu()
            if not torch.isfinite(out).all():
                raise FloatingPointError("Non-finite predictions")
            for image, gt, pred, i in zip(x.numpy(), y.numpy(), (out[:, 1] > out[:, 0]).numpy(), ids.tolist()):
                items.append(measure(index[i], pred, gt))
                if which == "best":
                    tiles[i] = panels(image, gt, pred)
        if [r["id"] for r in items] != cfg["eval_ids"]:
            raise ValueError("Incomplete evaluation")
        epoch = saved["history"][-1]
        result = summary(items)
        result.update(epoch=epoch["epoch"], logged_iou=epoch["eval_iou"],
                      checkpoint_sha256=sha256(path.read_bytes()).hexdigest())
        results[which] = result
        table(output/f"{which}_samples.csv", items)
        table(output/f"{which}_groups.csv", list(breakdown(items)))
        if which == "best":
            sheet(output, items, tiles)
    results.update(device=device, validation_sha256=key)
    (output/"summary.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "xpu"], default="cpu")
    print(evaluate(**vars(parser.parse_args())))
