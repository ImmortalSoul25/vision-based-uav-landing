"""Run in uav-landing-ml. Synthetic fixtures require no user data or downloads."""
import hashlib
import json
import random

import pytest
torch = pytest.importorskip("torch")
import numpy as np
from PIL import Image

from ml.segmentation import LandingDataset, Metrics, load_pair, manifest, network, objective, transform
from ml.train import checkpoint, loader, restore, run_epoch, subset, train


def test_manifest_gate(tmp_path):
    with pytest.raises(ValueError):
        manifest(tmp_path, "test")
    raw = b'{"split":"train","training_ready":true,"domain":"synthetic"}\n'
    (tmp_path/"train.jsonl").write_bytes(raw)
    report = dict(ignore_index=255, manifests=dict(train=hashlib.sha256(raw).hexdigest()),
                  counts=dict(train=dict(images=1)))
    (tmp_path/"report.json").write_text(json.dumps(report))
    assert len(manifest(tmp_path, "train")[0]) == 1
    (tmp_path/"train.jsonl").write_bytes(raw+raw)
    with pytest.raises(ValueError):
        manifest(tmp_path, "train")


def test_pinned_pngs(tmp_path):
    row = dict(id=0, width=4, height=1, split="train")
    for folder, field, image in [("images", "source", Image.new("RGB", (4, 1))),
                                 ("classes", "classes", Image.fromarray(np.uint8([[0, 1, 2, 255]]))),
                                 ("binary", "binary", Image.fromarray(np.uint8([[0, 1, 0, 255]])))]:
        (tmp_path/folder).mkdir()
        row[field] = f"{folder}/000000.png"
        image.save(tmp_path/row[field])
    for field, key in (("source", "sha256"), ("classes", "mask_sha256")):
        row[key] = hashlib.sha256((tmp_path/row[field]).read_bytes()).hexdigest()
    assert load_pair(tmp_path, row)[1].getpixel((3, 0)) == 255
    Image.new("L", (4, 1)).save(tmp_path/row["binary"])
    with pytest.raises(ValueError, match="supervision"):
        load_pair(tmp_path, row)
    row["source"] = "../a.png"
    with pytest.raises(ValueError, match="path"):
        load_pair(tmp_path, row)


def test_geometry_alignment_and_padding():
    mask = np.zeros((48, 96), np.uint8)
    mask[:, :32] = 1
    im = Image.fromarray(mask*255).convert("RGB")
    x, y = transform(im, Image.fromarray(mask), (96, 96), random.Random(1))
    assert (y[:24] == 255).all() and set(y.unique().tolist()) == {0, 1, 255}
    assert (y[48, -10] == 1) and (y[48, 10] == 0)
    assert ((x[0] > 0) == (y == 1))[y != 255].float().mean() > .98
    for a, b in zip((x, y), transform(im, Image.fromarray(mask), (96, 96), random.Random(1))):
        torch.testing.assert_close(a, b)


def test_invalid_supervision():
    with pytest.raises(ValueError):
        transform(Image.new("RGB", (32, 32)), Image.new("L", (32, 32), 255), (32, 32))
    with pytest.raises(ValueError):
        LandingDataset(None, [{"split": "validation"}], (32, 32), augment=True)
    with pytest.raises(ValueError):
        subset([{"split": "test"}])
    with pytest.raises(ValueError):
        train(None, mode="full", fast_bn=True)


def test_objective_and_ignore():
    x = torch.zeros((1, 2, 1, 3), requires_grad=True)
    y = torch.tensor([[[0, 1, 255]]])
    loss = objective(x, y)
    assert loss.item() == pytest.approx(.5*(np.log(2)+1-2/3))
    loss.backward()
    assert torch.equal(x.grad[..., 2], torch.zeros_like(x.grad[..., 2]))
    assert x.grad[0, 1, 0, 0] > 0 and x.grad[0, 1, 0, 1] < 0
    assert objective(x, torch.full_like(y, 255)).item() == 0
    with pytest.raises(ValueError):
        objective(x, y, 0)


def test_metrics():
    y = torch.tensor([[[0, 1, 1, 255]], [[0, 0, 0, 255]], [[0, 0, 0, 255]]])
    p = torch.tensor([[[0, 1, 0, 1]], [[1, 0, 0, 1]], [[0, 0, 0, 1]]])
    m = Metrics()
    m.update(torch.stack((1-p, p), 1), y)
    r = m.summary()
    assert r["iou"] == pytest.approx(1/3)
    assert r["precision"] == r["recall"] == r["dice"] == r["negative_frame_rate"] == .5
    assert r["tn"] == 6 and r["neg"] == 2
    assert Metrics().summary()["iou"] is None


def test_checkpoint_next_step(tmp_path):
    class Toy(torch.nn.Conv2d):
        def forward(self, x):
            return {"out": super().forward(x)}
    model = Toy(3, 2, 1)
    opt = torch.optim.AdamW(model.parameters(), lr=.01)
    data = [(torch.randn(2, 3, 4, 4), torch.randint(2, (2, 4, 4)), [0, 1])]
    run_epoch(model, data, "cpu", 3., opt)
    file = tmp_path/"last.pt"
    checkpoint(file, dict(model=model.state_dict(), optimizer=opt.state_dict(),
                          config={"v": 1}, history=[1], rng=torch.get_rng_state()))
    run_epoch(model, data, "cpu", 3., opt)
    expected = model.weight.detach().clone()
    with pytest.raises(ValueError):
        restore(file, model, opt, {"v": 2})
    assert restore(file, model, opt, {"v": 1}) == [1]
    run_epoch(model, data, "cpu", 3., opt)
    torch.testing.assert_close(expected, model.weight, rtol=0, atol=0)
    run_epoch(model, data, "cpu", 3.)
    assert not model.training


def test_network_shape():
    torch.set_num_threads(2)
    model = network().eval()
    with torch.no_grad():
        assert model(torch.zeros(2, 3, 72, 128))["out"].shape == (2, 2, 72, 128)

def test_negative_visibility_ranking():
    rows = [dict(id=i, split="train", dataset=name, pixels={"1": pos, "2": area})
            for i, (name, pos, area) in enumerate([
                ("track", 10, 0), ("track", 9, 1), ("parking", 0, 1), ("parking", 0, 99)])]
    assert [r["id"] for r in subset(rows, True)] == [0, 3]
    assert [r["id"] for r in subset(rows)] == [0, 2]


def test_batch_order_replay():
    class Indices(torch.utils.data.Dataset):
        seed = 3

        def __len__(self):
            return 20

        def __getitem__(self, i):
            return i

    def order(epoch):
        return torch.cat(list(loader(Indices(), epoch, 4, True))).tolist()
    assert order(4) == order(4)
    assert order(4) != order(5)
