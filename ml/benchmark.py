"""Module 13.2I.0. Offline FP32 segmentation training throughput on generated data."""

import argparse
import csv
import json
import math
from pathlib import Path
import platform
import statistics
import time

import psutil
import torch
import torchvision
from torchvision.models.segmentation import lraspp_mobilenet_v3_large


def estimate_seconds(images: int, epochs: int, batch: int, step_ms: float) -> float:
    """Count a partial final batch at the full measured cost."""
    if min(images, epochs, batch) <= 0 or not math.isfinite(step_ms) or step_ms <= 0:
        raise ValueError("Expected positive sample counts and step time")
    return math.ceil(images / batch) * epochs * step_ms / 1000


def probe(device: str) -> str:
    """Check arithmetic and its gradient on the requested device before benchmarking."""
    if device != "cpu" and not getattr(torch, device).is_available():
        raise RuntimeError(f"{device} unavailable")
    x = torch.tensor([1., -2., 3.], device=device, requires_grad=True)
    x.square().sum().backward()
    torch.testing.assert_close(x.grad.cpu(), torch.tensor([2., -4., 6.]))
    return platform.processor() if device == "cpu" else getattr(torch, device).get_device_name(0)


def benchmark(device: str, mode: str, width: int, height: int, batch: int,
              steps: int, warmup: int) -> dict:
    """Time complete optimizer steps. Inputs already reside on the selected device."""
    if (mode not in ("head", "full") or min(width, height) < 64
            or batch < 2 or min(steps, warmup) < 1):
        raise ValueError("Use head/full, dimensions >=64, batch >=2 and positive step counts")
    torch.manual_seed(42)
    backend = None if device == "cpu" else getattr(torch, device)
    if backend:
        backend.empty_cache()
        backend.reset_peak_memory_stats()
    model = lraspp_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=2)
    model.train()
    if mode == "head":
        model.backbone.requires_grad_(False)
        model.backbone.eval()
    model.to(device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=1e-4, foreach=False)
    # Generate on CPU so all backends receive the same data and initial weights.
    images = torch.randn(batch, 3, height, width).to(device)
    targets = torch.randint(2, (batch, height, width)).to(device)
    process = psutil.Process()
    samples = []
    losses = []
    rss = process.memory_info().rss
    before = None
    for i in range(warmup + steps):
        if i == warmup:
            before = parameters[-1].detach().cpu().clone()
        if backend:
            backend.synchronize()
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)["out"]
        loss = torch.nn.functional.cross_entropy(logits, targets)
        loss.backward()
        optimizer.step()
        if backend:
            backend.synchronize()
        elapsed = 1000 * (time.perf_counter() - start)
        rss = max(rss, process.memory_info().rss)
        value = loss.item()
        if not math.isfinite(value):
            raise ArithmeticError("Non-finite loss")
        if i >= warmup:
            samples.append(elapsed)
            losses.append(value)
        del logits, loss
    delta = (parameters[-1].detach().cpu() - before).abs().max().item()
    if not math.isfinite(delta) or delta == 0:
        raise ArithmeticError("No finite classifier update")
    mean = statistics.fmean(samples)
    return dict(device=device, mode=mode, width=width, height=height, batch=batch,
                trainable=sum(p.numel() for p in parameters), steps=steps, warmup=warmup,
                mean_ms=mean, median_ms=statistics.median(samples),
                p95_ms=sorted(samples)[math.ceil(.95 * steps) - 1], images_s=batch * 1000 / mean,
                sampled_rss_mib=rss / 2**20,
                peak_tensor_mib=backend.max_memory_allocated()/2**20 if backend else None,
                first_loss=losses[0], last_loss=losses[-1], max_bias_change=delta,
                seconds_82x10=estimate_seconds(82, 10, batch, mean),
                hours_2000x50=estimate_seconds(2000, 50, batch, mean)/3600)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "xpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--batches", type=int, nargs="+", default=[2, 4])
    parser.add_argument("--sizes", nargs="+", default=["256x256", "320x320", "512x288"])
    parser.add_argument("--modes", nargs="+", choices=("head", "full"), default=["head", "full"])
    args = parser.parse_args()
    try:
        sizes = [tuple(map(int, s.lower().split("x"))) for s in args.sizes]
        if any(len(s) != 2 or min(s) < 64 for s in sizes):
            raise ValueError()
    except ValueError:
        parser.error("Expected WIDTHxHEIGHT with each dimension >=64")
    if min(args.batches) < 2 or min(args.steps, args.warmup, args.threads) < 1:
        parser.error("Batch must be >=2 and counts must be positive")
    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=False)
    info = dict(python=platform.python_version(), os=platform.platform(), torch=torch.__version__,
                torchvision=torchvision.__version__, threads=torch.get_num_threads(),
                physical_cores=psutil.cpu_count(False), logical_cores=psutil.cpu_count(),
                ram_gib=psutil.virtual_memory().total / 2**30, devices={}, errors=[])
    path = args.output / "hardware.json"
    devices = ["cpu", "xpu", "cuda"] if args.device == "auto" else [args.device]
    results = []
    with (args.output / "benchmark.csv").open("w", newline="") as out:
        for device in devices:
            try:
                info["devices"][device] = probe(device)
            except (RuntimeError, AssertionError, AttributeError) as exc:
                info["devices"][device] = str(exc)
                print(device, exc, flush=True)
                if args.device != "auto" or device == "cpu" or not str(exc).endswith(" unavailable"):
                    info["errors"].append(str(exc))
                path.write_text(json.dumps(info, indent=2))
                continue
            path.write_text(json.dumps(info, indent=2))
            for w, h in sizes:
                for batch in args.batches:
                    for mode in args.modes:
                        try:
                            row = benchmark(device, mode, w, h, batch, args.steps, args.warmup)
                        except (RuntimeError, ArithmeticError) as exc:
                            message = f"{device} {mode} {w}x{h} batch {batch}: {exc}"
                            print(message, flush=True)
                            info["errors"].append(message)
                            path.write_text(json.dumps(info, indent=2))
                            continue
                        if not results:
                            writer = csv.DictWriter(out, fieldnames=list(row))
                            writer.writeheader()
                        results.append(row)
                        writer.writerow(row)
                        out.flush()
                        print(device, mode, w, h, batch, round(row["images_s"], 2), "images/s", flush=True)
    if info["errors"] or not results:
        raise SystemExit("Incomplete benchmark. See hardware.json")


if __name__ == "__main__":
    main()
