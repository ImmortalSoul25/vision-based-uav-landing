"""Run with the isolated ML environment. No private footage or network needed."""

import csv
import json
import sys

import pytest

pytest.importorskip("torch")
from ml import benchmark as bench


def test_projection_counts_partial_batch():
    assert bench.estimate_seconds(82, 10, 4, 100.) == pytest.approx(21.)


@pytest.mark.parametrize("values", [(0, 1, 1, 1), (1, -1, 2, 1), (2, 1, 0, 1),
                                    (1, 2, 1, float("nan"))])
def test_invalid_projection(values):
    with pytest.raises(ValueError):
        bench.estimate_seconds(*values)


def test_invalid_shape():
    with pytest.raises(ValueError):
        bench.benchmark("cpu", "full", 0, 64, 2, 1, 1)


def test_smoke_and_preserve_results(tmp_path, monkeypatch):
    output = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", ["benchmark", "--device", "cpu", "--output", str(output),
                                     "--sizes", "96x64", "--batches", "2", "--threads", "2",
                                     "--steps", "2", "--warmup", "1"])
    bench.main()
    assert not json.loads((output / "hardware.json").read_text())["errors"]
    with (output / "benchmark.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [r["mode"] for r in rows] == ["head", "full"]
    assert int(rows[0]["trainable"]) < int(rows[1]["trainable"])
    for row in rows:
        assert float(row["max_bias_change"]) > 0
        assert float(row["images_s"]) * float(row["mean_ms"]) == pytest.approx(2000)
        assert float(row["sampled_rss_mib"]) > 0
    with pytest.raises(FileExistsError):
        bench.main()


def test_explicit_unavailable_device(tmp_path, monkeypatch):
    output = tmp_path / "missing"
    monkeypatch.setattr(bench.torch.xpu, "is_available", lambda: False)
    monkeypatch.setattr(sys, "argv", ["benchmark", "--device", "xpu", "--output", str(output)])
    with pytest.raises(SystemExit):
        bench.main()
    assert json.loads((output / "hardware.json").read_text())["errors"] == ["xpu unavailable"]
