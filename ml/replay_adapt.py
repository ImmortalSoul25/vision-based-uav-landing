"""Replay a selected O or P checkpoint through the unchanged N protocol."""
import argparse
import json
from pathlib import Path

import torch

from ml.infer_video import checksum, infer
from ml.segmentation import network


def replay(root: Path, mode: str, device="xpu"):
    path = root/(mode+".pt")
    sha = checksum(path)
    if sha != (root/(mode+".sha256")).read_text():
        raise ValueError("Pilot checkpoint changed")
    state = torch.load(path, map_location="cpu", weights_only=True)
    logs = json.loads((root/(mode+".json")).read_bytes())
    if state["mode"] != mode or state["epoch"] != max(logs, key=lambda r: r["validation"]["iou"])["epoch"]:
        raise ValueError("Wrong selection")
    model = network()
    model.load_state_dict(state["model"], strict=True)
    infer(Path("results/ml/n_inputs"), root/(mode+"_pred"), device=device,
          candidate=(model.eval(), sha))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("mode", choices=["transfer", "mixed", "control", "balanced"])
    parser.add_argument("--device", choices=["cpu", "xpu"], default="xpu")
    replay(**vars(parser.parse_args()))
