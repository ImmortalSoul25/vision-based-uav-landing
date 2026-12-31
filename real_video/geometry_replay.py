"""R.9. Replay native observations without supplying reference labels to detectors."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from real_video.adaptation_review import ROOT
from real_video.geometry_recovery import Recovery
from real_video.neural_inputs import ROOT as DATA
from real_video.neural_report import checked, save
from real_video.video_reader import VideoReader

METHODS = ("classical", "expanded", "gated", "refined")


def replay(job):
    out, e = job
    cv2.setNumThreads(1)
    name = e["clip"]
    folder = ROOT/"n_inputs"/name
    path = checked(DATA/e["path"], e["sha256"])
    logs = list(map(json.loads, checked(folder/"frames.jsonl", e["log_hash"]).read_bytes().splitlines()))
    detector = Recovery()
    timings = []
    with VideoReader(path) as reader, (out/(name+".jsonl")).open("w") as stream:
        for frame in reader:
            i = frame.index
            log = logs[i]
            if (i != log["frame"] or frame.clock != log["clock"] or abs(frame.seconds-log["timestamp_s"]) > 1e-6
                    or frame.image.shape[:2] != (e["height"], e["width"])):
                raise ValueError("Source alignment changed")
            start = perf_counter()
            raw, gated, refined, diag = detector.process(frame.image, frame.seconds, log["surface"])
            timings.append(1000*(perf_counter()-start))
            record = dict(frame=i, timestamp=frame.seconds, classical=log["surface"], expanded=raw,
                          gated=gated, refined=refined, extra_ms=timings[-1], **diag)
            print(json.dumps(record, allow_nan=False), file=stream)
    if len(timings) != len(logs) or len(logs) != e["frames"]:
        raise ValueError("Incomplete replay")
    print(name, len(timings), flush=True)
    return dict(clip=name, frames=len(logs), median_ms=np.median(timings), p95_ms=np.percentile(timings, 95))


def run(out, workers=3):
    if workers < 1:
        raise ValueError("Invalid workers")
    entries = json.loads((ROOT/"n_inputs/clips.json").read_bytes())
    out.mkdir(parents=True)
    os.environ.setdefault("OPENCV_FFMPEG_THREADS", "1")
    with ProcessPoolExecutor(workers) as pool:
        summary = list(pool.map(replay, [(out, e) for e in entries]))
    save(out/"timings.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    run(**vars(parser.parse_args()))
