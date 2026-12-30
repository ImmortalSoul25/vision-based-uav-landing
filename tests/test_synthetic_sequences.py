"""Offline regressions for K.2–10, without recorded aircraft or cloud services."""
import json

import numpy as np
import pytest

from camera.camera_model import PinholeCamera
from camera.onboard_camera import CameraPose
from simulation.synthetic_audit import audit, features, samples
from simulation.synthetic_dataset import Scene
from simulation.synthetic_sequences import generate, sequence, verify_sequences
from simulation.synthetic_world import (LAYOUTS, NEGATIVES, Renderer, World, distort, layout,
                                        texture)


def world(name):
    kind = name if name not in NEGATIVES else "curve_only"
    return World(Scene(kind, 8, 100), name, "clear", "asphalt", 3, 0.)


def test_material_field():
    first = texture(np.random.default_rng(1))
    np.testing.assert_array_equal(first, texture(np.random.default_rng(1)))
    assert first.std() > 5 and not np.array_equal(first, texture(np.random.default_rng(2)))


def test_irregular_shoulders_and_branch():
    x = np.full(5, 53.)
    y = np.array([-10., -2., 0., 3., 12.])
    assert layout(world("junction"), x, y).tolist() == [0, 255, 255, 255, 2]
    assert layout(world("marked"), x, np.full(5, 10.)).tolist() == [2]*5
    x = np.linspace(0, 100, 200)
    assert set(layout(world("campus"), x, np.full_like(x, 4.))) == {1, 2}


@pytest.mark.parametrize("name", LAYOUTS)
def test_visibility_and_negatives(name):
    renderer = Renderer(PinholeCamera(192, 108), world(name))
    pose = CameraPose(12, 0, 6, 0, -6, 0)
    image, mask, hidden = renderer.render(pose, 1, 3)
    assert image.shape == (108, 192, 3)
    assert set(np.unique(mask)) <= {0, 1, 2, 255}
    assert (mask == 255).any()
    if name in NEGATIVES:
        assert not (mask == 1).any() and hidden == 0
    else:
        assert hidden > 0 and (mask == 1).any()
    sharp, other, _ = renderer.render(pose, 1, 1)
    assert not np.array_equal(sharp, image)
    np.testing.assert_array_equal(other, mask)


def test_shared_lens_map():
    v, u = np.indices((4, 5), np.float32)
    mask = np.zeros((4, 5), np.uint8)
    mask[:, 2] = 2
    image = np.repeat(mask[:, :, None], 3, axis=2)
    result, ids = distort(image, mask, (u+1, v))
    assert np.all(ids[:, -1] == 255)
    np.testing.assert_array_equal(result[:, :-1, 0], ids[:, :-1])
    assert np.all(ids[:, 1] == 2)


def test_time_and_dynamics():
    steps = list(sequence(20, 0, 7))
    assert steps == list(sequence(20, 0, 7))
    assert len({s[0] for s in steps}) == 1
    assert steps[-1][2]["time_s"] == 6
    assert len({s[2]["wind_mps"] for s in steps}) > 1
    assert np.all(np.diff([s[1].distance_m for s in steps]) < 0)
    assert np.all(np.diff([s[1].altitude_m for s in steps]) < 0)


def test_quality_and_manifest(tmp_path):
    out = tmp_path/"test"
    assert generate(out, groups=2, frames=3, width=128, height=72)["classes"] == 6
    rows = samples(out)
    real = tmp_path/"real"
    real.mkdir()
    mock = dict(dataset="videos", extracted="one.png", family="fixture")
    (real/"one.png").write_bytes((out/rows[0]["source"]).read_bytes())
    (real/"samples.jsonl").write_text(json.dumps(mock))
    report = audit(out, real)
    assert report["sizes"] == {"real": 1, "synthetic": 6}
    assert features(np.zeros((90, 160, 3), np.uint8))["edge_pct"] == 0
    rows[2]["frame"] = 0
    (out/"samples.jsonl").write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="sequence"):
        verify_sequences(out)


def test_failures(tmp_path):
    with pytest.raises(ValueError):
        generate(tmp_path/"bad", frames=1)
    with pytest.raises(ValueError):
        generate(tmp_path/"bad", fov=180)
    with pytest.raises(ValueError):
        list(sequence(0, 1, 0))
