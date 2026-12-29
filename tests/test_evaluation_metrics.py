"""Regression tests for the recorded-video baseline, independent of private clips."""

import csv
import json

import pytest

from real_video.dataset import digest
from real_video.evaluate_dataset import accuracy, report
from real_video.evaluation_metrics import classify, detection_counts, edge_errors, measure, polygon_iou
from real_video.temporal import intervals, jumps, latency


def frame(i=0, present=True):
    return dict(frame=i, clock="decoder", timestamp_s=i/10, paired_ms=10, geometry_status="test",
                mode="GEOMETRY_ONLY" if present else "LOST", HSV_candidate=False,
                Contrast_candidate=False, left_a=0, left_b=10, right_a=0, right_b=90,
                left_y_min=0, right_y_min=0, left_y_max=99, right_y_max=99)


LABEL = dict(frame=0, timestamp_s=0, clock="decoder", visibility="full", provenance="manual",
             left=[[10, 99], [10, 0]], right=[[90, 0], [90, 99]],
             polygon=[[10, 0], [90, 0], [90, 99], [10, 99]], threshold=[[10, 99], [90, 99]])
VIDEO = dict(width=100, height=100, fps=10, frames=1)


def test_whole_width():
    row = dict(frame(), left_b=30, right_b=70, right_y_max=49)
    score = measure(row, LABEL, "edges", VIDEO)
    assert score["coverage"] == .5 and score["center_mae_px"] == 0
    assert score["result"] == "too_narrow" and score["worst_edge"] == .25
    assert classify(score, .25) == "match"
    assert edge_errors(dict(row, left_y_min=49), LABEL, 100)["issue"] == "no_common_rows"
    assert edge_errors(row, dict(LABEL, right=LABEL["left"]), 100)["issue"] == "ambiguous_label"


def test_polygon():
    row = dict(frame(), HSV_candidate=True)
    for i, (x, y) in enumerate(LABEL["polygon"]):
        row.update({f"HSV_x{i}": x, f"HSV_y{i}": y})
    score = measure(row, LABEL, "HSV", VIDEO)
    assert score["iou"] == 1 and score["threshold_mae_px"] == 0
    assert measure(row, dict(LABEL, polygon=[]), "HSV", VIDEO)["result"] == "skip"
    with pytest.raises(ValueError):
        polygon_iou([], LABEL["polygon"], 100, 100)


def test_counts_and_provenance():
    scores = [dict(clip="x", target="whole_track", **measure(r, dict(LABEL, visibility=v), "edges", VIDEO))
              for r, v in [(frame(), "full"), (dict(frame(), left_b=40), "full"),
                           (frame(), "absent"), (frame(0, False), "absent"),
                           (frame(0, False), "full"), (frame(), "uncertain")]]
    counts = detection_counts(scores, .1)
    assert counts == dict(limit=.1, eligible=5, skipped=1, tp=1, fp=2, fn=2, tn=1,
                          misplaced=1, precision=1/3, recall=1/3)
    scores[0]["provenance"] = "draft"
    assert len(accuracy(scores)) == 18


def test_gaps():
    rows = [frame(i, p) for i, p in enumerate([False, True, False, True, False])]
    rows[3]["timestamp_s"] = .35
    summary, gaps = intervals(rows, "edges", 10)
    assert [g["kind"] for g in gaps] == ["initial", "reacquired", "terminal"]
    assert summary["median_reacquisition_s"] == pytest.approx(.15)
    assert intervals(rows, "HSV", 10)[1][0]["kind"] == "never_seen"
    assert not intervals([frame()], "edges", 10)[1]
    with pytest.raises(ValueError):
        intervals(rows[::-1], "HSV", 10)


def test_motion_and_time():
    rows = [frame(), dict(frame(1), left_b=20, paired_ms=110), frame(2, False)]
    assert jumps(rows, 100)[0]["fraction"] == .05
    assert latency(rows, 10)["over_budget"] == 1
    with pytest.raises(ValueError):
        latency(rows, 0)


def test_cached_report(tmp_path):
    (tmp_path/"clips.json").write_text('["example"]')
    folder = tmp_path/"example"
    folder.mkdir()
    path = folder/"frames.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(frame()))
        writer.writeheader()
        writer.writerow(frame())
    meta = dict(clip="example", split="development", target="runway", video=VIDEO,
                labels=[LABEL], frames_sha256=digest(path))
    (folder/"manifest.json").write_text(json.dumps(meta))
    report(tmp_path, "development")
    assert (tmp_path/"overview.png").stat().st_size
    with (tmp_path/"scores.csv").open() as stream:
        assert [r["result"] for r in csv.DictReader(stream)] == ["match", "miss", "miss"]
    with pytest.raises(ValueError):
        report(tmp_path, "holdout")
    path.write_text("changed")
    with pytest.raises(ValueError):
        report(tmp_path, "development")
