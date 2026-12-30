"""Pixel geometry, provenance and native segmentation output."""
import json

import numpy as np
import pytest

from simulation.synthetic_dataset import (CameraPose, PinholeCamera, Scene, generate,
                                          ground, render, surface, verify_batch)


def test_ground_roundtrip():
    camera = PinholeCamera(160, 90)
    pose = CameraPose(35, 2, 7, 8, -4, 3)
    x, y, valid = ground(camera, pose)
    assert valid.any() and not valid.all()
    v, u = np.where(valid)
    points = np.column_stack((x[valid], y[valid], np.zeros(len(v))))
    pixels, ok = camera.project_world_points(points, [-35, 2, -7], 8, -4, 3)
    assert ok.all()
    np.testing.assert_allclose(pixels, np.column_stack((u, v)), atol=1e-7)


def test_junction_and_bend():
    x = np.array([0., 53., 53., 53., 100., 120., 120.])
    y = np.array([0., 0., 12., -12., 5., 0., 10.])
    assert surface(Scene("junction", 10, 100), x, y).tolist() == [1, 255, 2, 0, 1, 0, 2]


def test_track_and_seed():
    camera = PinholeCamera(160, 90)
    pose = CameraPose(15, 0, 5, 0, -3, 0)
    scene = Scene("track", 8, 100)
    image, labels = render(camera, pose, scene, 4)
    second, mask = render(camera, pose, scene, 7)
    assert not np.array_equal(image, second)
    np.testing.assert_array_equal(labels, mask)
    np.testing.assert_array_equal(render(camera, pose, scene, 4)[0], image)
    x, y, valid = ground(camera, pose)
    target = valid & (x >= 0) & (x <= 100) & (np.abs(y) <= 4)
    assert target.any()
    np.testing.assert_array_equal(labels == 1, target)


def test_invalid():
    with pytest.raises(ValueError):
        Scene("unknown", 1, 1)
    with pytest.raises(ValueError):
        ground(PinholeCamera(), CameraPose(1, 0, 0, 0, 0, 0))


def test_batch(tmp_path):
    folder = tmp_path/"batch"
    assert generate(folder, 6, width=160, height=90)["classes"] == 24
    rows = list(map(json.loads, (folder/"samples.jsonl").read_bytes().splitlines()))
    assert all(not r["training_ready"] and r["split"] == "unsplit" for r in rows)
    assert all(not r["pixels"]["1"] for r in rows[-4:])
    for i in range(0, 24, 4):
        assert len({r["group"] for r in rows[i:i+4]}) == 1
    with pytest.raises(FileExistsError):
        generate(folder)
    (folder/rows[0]["source"]).write_bytes(b"wrong")
    with pytest.raises(ValueError, match="mismatch"):
        verify_batch(folder)
