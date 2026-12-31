"""M.1–M.6. Frozen binary supervision, transforms, objective and metrics."""
from hashlib import sha256
import json
import math
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageEnhance
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset
from torchvision.models.segmentation import lraspp_mobilenet_v3_large
from torchvision.transforms.functional import normalize, pil_to_tensor

MEAN = (.485, .456, .406)
STD = (.229, .224, .225)
IGNORE = 255


def manifest(folder: Path, split: str):
    """Read only permitted partitions and check the exact M input contract."""
    if split not in ("train", "validation"):
        raise ValueError("Only train and validation are enabled")
    report = json.loads((folder/"report.json").read_bytes())
    raw = (folder/f"{split}.jsonl").read_bytes()
    key = sha256(raw).hexdigest()
    if key != report["manifests"][split] or report["ignore_index"] != IGNORE:
        raise ValueError("Manifest or ignore index changed")
    rows = list(map(json.loads, raw.splitlines()))
    if not rows or len(rows) != report["counts"][split]["images"]:
        raise ValueError("Empty or incomplete partition")
    for r in rows:
        if (r["split"] != split or r["training_ready"] is not (split == "train")
                or r["domain"] != "synthetic"):
            raise ValueError("Wrong partition or domain")
    return rows, key


def load_pair(root: Path, row: dict):
    """Validate native PNGs and derive binary labels from the pinned class map."""
    arrays = []
    for field, folder, mode in (("source", "images", "RGB"), ("classes", "classes", "L"),
                                ("binary", "binary", "L")):
        name = f"{folder}/{row['id']:06d}.png"
        if row[field] != name:
            raise ValueError("Unexpected sample path")
        path = root/name
        expected = row.get({"source": "sha256", "classes": "mask_sha256"}.get(field))
        if field != "binary" and sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Source checksum mismatch: {name}")
        with Image.open(path) as im:
            if im.mode != mode or im.size != (row["width"], row["height"]):
                raise ValueError(f"Invalid mode or dimensions: {name}")
            arrays.append(im.copy())
    image, classes, binary = arrays
    labels = np.asarray(classes)
    if (not np.isin(labels, [0, 1, 2, 3, IGNORE]).all() or np.all(labels == IGNORE)
            or not np.array_equal(np.where(labels == IGNORE, IGNORE, labels == 1), binary)):
        raise ValueError(f"Invalid supervision for {row['id']}")
    return image, binary


def transform(image, mask, size, rng=None):
    """Aspect-preserving resize with ignored padding. Geometry always shared."""
    w, h = size
    if image.size != mask.size or min(w, h) < 32:
        raise ValueError("Invalid image/mask size")
    if rng is not None:
        if rng.random() < .5:
            image, mask = (im.transpose(Image.Transpose.FLIP_LEFT_RIGHT) for im in (image, mask))
        angle = rng.uniform(-5, 5)
        image = image.rotate(angle, Image.Resampling.BILINEAR, fillcolor=(124, 116, 104))
        mask = mask.rotate(angle, Image.Resampling.NEAREST, fillcolor=IGNORE)
        image = ImageEnhance.Brightness(image).enhance(rng.uniform(.85, 1.15))
        image = ImageEnhance.Contrast(image).enhance(rng.uniform(.9, 1.1))
    factor = min(w/image.width, h/image.height)
    inner = tuple(max(1, round(n*factor)) for n in image.size)
    offset = ((w-inner[0])//2, (h-inner[1])//2)
    rgb = Image.new("RGB", size, (124, 116, 104))
    ids = Image.new("L", size, IGNORE)
    rgb.paste(image.resize(inner, Image.Resampling.BILINEAR), offset)
    ids.paste(mask.resize(inner, Image.Resampling.NEAREST), offset)
    x = normalize(pil_to_tensor(rgb).float()/255., MEAN, STD)
    y = pil_to_tensor(ids)[0].long()
    if not (y != IGNORE).any():
        raise ValueError("No supervision after resize")
    return x, y


class LandingDataset(Dataset):
    def __init__(self, root, rows, size, seed=0, augment=False):
        if not rows or (augment and any(r["split"] != "train" for r in rows)):
            raise ValueError("Only nonempty training data can be augmented")
        self.root, self.rows, self.size = root, rows, size
        self.seed, self.augment, self.epoch = seed, augment, 0
        self.cache = None

    def preload(self):
        """Pin verified source pairs in host memory, before random transforms."""
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(4) as pool:
            self.cache = list(pool.map(lambda r: load_pair(self.root, r), self.rows))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        rng = random.Random(f"{self.seed}/{self.epoch}/{row['id']}") if self.augment else None
        pair = self.cache[index] if self.cache is not None else load_pair(self.root, row)
        x, y = transform(*pair, self.size, rng)
        return x, y, row["id"]


def network():
    return lraspp_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=2)


def objective(logits, target, weight=3.):
    """Weighted binary CE and batch soft Dice, both over known pixels only."""
    if (not math.isfinite(weight) or weight <= 0 or logits.ndim != 4 or logits.size(1) != 2
            or logits[:, 0].shape != target.shape):
        raise ValueError("Invalid logits, mask or target weight")
    known = (target != IGNORE).float()
    truth = (target == 1).float()
    margin = logits[:, 1]-logits[:, 0]
    coeff = known*(1+(weight-1)*truth)
    ce = (F.binary_cross_entropy_with_logits(margin, truth, reduction="none")*coeff).sum()
    prob = margin.sigmoid()*known
    dice = (2*(prob*truth).sum()+1)/(prob.sum()+truth.sum()+1)
    return .5*(ce/coeff.sum().clamp_min(1)+1-dice)


class Metrics:
    """Micro pixel metrics and negative frames with any false foreground pixel."""
    def __init__(self):
        self.tp = self.fp = self.fn = self.tn = self.neg = self.false_frames = 0

    def update(self, logits, target):
        pred = (logits[:, 1] > logits[:, 0]).detach().cpu().numpy()
        y = target.cpu().numpy()
        if pred.shape != y.shape or not np.isin(y, [0, 1, IGNORE]).all():
            raise ValueError("Invalid metric inputs")
        self.tp += int((pred & (y == 1)).sum())
        self.fp += int((pred & (y == 0)).sum())
        self.fn += int((~pred & (y == 1)).sum())
        self.tn += int((~pred & (y == 0)).sum())
        negative = ~(y == 1).any((1, 2)) & (y == 0).any((1, 2))
        self.neg += int(negative.sum())
        self.false_frames += int((negative & (pred & (y == 0)).any((1, 2))).sum())

    def summary(self):
        def ratio(n, d):
            return n/d if d else None
        a, b, c = self.tp, self.fp, self.fn
        return dict(vars(self), iou=ratio(a, a+b+c), dice=ratio(2*a, 2*a+b+c),
                    precision=ratio(a, a+b), recall=ratio(a, a+c),
                    negative_frame_rate=ratio(self.false_frames, self.neg))
