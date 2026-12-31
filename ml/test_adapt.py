import random

import numpy as np
from PIL import Image
import pytest

torch = pytest.importorskip("torch")
from ml.adapt import Pilot, augment, initialize, partial


def test_partial_exclusion():
    mask = np.full((100, 100), 255, np.uint8)
    mask[:, 30:70] = 1
    y = np.asarray(partial(mask))
    assert y[50, 50] == y[80, 29] == 255
    assert y[80, 50] == 1 and y[80, 1] == 0
    with pytest.raises(ValueError):
        partial(np.zeros_like(mask))


def test_reproducible_zoom():
    pair = Image.new("RGB", (64, 64)), Image.new("L", (64, 64), 1)
    a = augment(*pair, random.Random(42))
    b = augment(*pair, random.Random(42))
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    assert set(a[1].unique().tolist()) <= {1, 255}


def test_mixed_slots():
    black = Image.new("RGB", (64, 64))
    ds = Pilot([(black, Image.new("L", (64, 64)))]*17, [(black, Image.new("L", (64, 64), 1))])
    assert len(ds) == 17
    assert [bool((ds[i][1] == 1).any()) for i in (0, 1, 16)] == [True, False, True]


def test_invalid_weights(tmp_path):
    file = tmp_path/"wrong.pth"
    file.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="ImageNet"):
        initialize(file)
