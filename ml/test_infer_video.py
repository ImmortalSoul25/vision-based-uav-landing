import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
from ml.infer_video import forward, load_model, tensor
from ml.segmentation import transform


def test_normalization_matches_training():
    rgb = np.random.default_rng(3).integers(256, size=(180, 320, 3), dtype=np.uint8)
    x, _ = transform(Image.fromarray(rgb), Image.new("L", (320, 180)), (320, 180))
    torch.testing.assert_close(tensor(rgb[None])[0], x)
    with pytest.raises(ValueError):
        tensor(rgb)


def test_checksum_before_loading(tmp_path):
    path = tmp_path/"fake.pt"
    path.write_bytes(b"wrong checkpoint")
    with pytest.raises(ValueError, match="frozen"):
        load_model(path)


def test_softmax_and_invalid():
    logits = torch.tensor([[[[1.]], [[2.]]]])
    def model(x):
        return {"out": x}
    assert forward(model, logits, "cpu").item() == pytest.approx(.7310586)
    with pytest.raises(ValueError):
        forward(model, logits*float("nan"), "cpu")
