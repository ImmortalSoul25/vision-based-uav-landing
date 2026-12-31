import numpy as np
import pytest

from real_video.adaptation_review import draft, select


def test_temporal_sampling():
    rows = [dict(surface="0", proxy="0", area="0") for _ in range(100)]
    rows[2]["surface"] = "1"
    rows[15]["change_fraction"] = ".4"
    rows[21]["area"] = ".5"
    ids = [i for i, reason in select(rows)]
    assert ids[:3] == [2, 15, 21]
    assert [i//10 for i in ids] == list(range(10))
    with pytest.raises(ValueError):
        list(select(rows[:9]))


def test_occlusion_and_boundary():
    ref = dict(polygon=[[30, 15], [100, 15], [100, 120], [30, 120]],
               ignore=[[40, 40], [60, 40], [60, 90], [40, 90]])
    mask = draft(ref)
    assert mask[60, 50] == mask[15, 60] == 255
    assert mask[35, 70] == 1 and mask[0, 0] == 0
    assert set(np.unique(mask)) == {0, 1, 255}
    ref["polygon"][0][0] = -1
    with pytest.raises(ValueError):
        draft(ref)
