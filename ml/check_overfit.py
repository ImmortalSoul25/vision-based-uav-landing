"""M.8 controlled experiment on the diagnostic set only. Never modify checkpoints."""
import argparse
import json
from pathlib import Path

import torch

from ml.segmentation import LandingDataset, manifest, network
from ml.train import loader, run_epoch, subset


def diagnose(folder: Path, root=Path("results/ml/k10"), release=Path("results/ml/l_final")):
    torch.set_num_threads(4)
    state = torch.load(folder/"last.pt", map_location="cpu", weights_only=True)
    cfg = state["config"]
    if cfg["mode"] != "overfit":
        raise ValueError("Statistics experiment restricted to training-only memorization")
    rows, key = manifest(release, "train")
    picks = subset(rows, cfg.get("hard_negatives", False))
    if key != cfg["train"] or [r["id"] for r in picks] != cfg["ids"]:
        raise ValueError("Changed diagnostic data")
    data = LandingDataset(root, picks, tuple(cfg["size"]))
    batches = list(loader(data, 0, len(data), False))
    model = network()
    model.load_state_dict(state["model"])
    before = run_epoch(model, batches, "cpu", cfg["weight"], preview=folder/"reloaded.png")
    # Replace buffers in memory with statistics from one pass of the complete fixed batch.
    for layer in model.modules():
        if isinstance(layer, torch.nn.BatchNorm2d):
            layer.train()
            layer.momentum = 1.
    with torch.no_grad():
        model(batches[0][0])
    for name, value in model.named_parameters():
        if not torch.equal(value, state["model"][name]):
            raise RuntimeError("Unexpected parameter update")
    after = run_epoch(model, batches, "cpu", cfg["weight"], preview=folder/"recalibrated.png")
    result = dict(epoch=state["history"][-1]["epoch"], original=before, recalibrated=after)
    (folder/"diagnosis.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(diagnose(parser.parse_args().folder))
