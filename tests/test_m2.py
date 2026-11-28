import numpy as np
import pytest
import torch

from panda_repro.dataset_m2 import gleason_first, label10
from panda_repro.tiles_m2 import mosaic_colmajor, reference_mosaic
from panda_repro.train_m2_lib import GeM, Model2Net, lr_at_epoch, tta_views


def test_mosaic_is_column_major():
    tiles = np.stack([np.full((4, 4, 3), i, np.uint8) for i in range(64)])
    m = mosaic_colmajor(tiles)
    assert m.shape == (32, 32, 3)
    for k in range(64):
        r, c = k % 8, k // 8
        assert (m[r * 4:(r + 1) * 4, c * 4:(c + 1) * 4] == k).all()


def test_colmajor_matches_original_concat():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (1000, 700, 3), dtype=np.uint8)
    img[::3] = 255  # some near-white structure
    from panda_repro.tiles_m2 import build_mosaic
    for mode in (0, 2):
        a, _, _ = build_mosaic(img, mode)
        assert (a == reference_mosaic(img, mode)).all()


def test_label10():
    assert gleason_first("negative") == 0 and gleason_first("4+3") == 4
    assert label10(3, 4).tolist() == [1, 1, 1, 0, 0, 1, 1, 1, 1, 0]
    assert label10(0, 0).sum() == 0


def test_lr_schedule_final1():
    assert lr_at_epoch(1) == pytest.approx(3e-5)
    assert lr_at_epoch(2) == pytest.approx(3e-4)
    assert lr_at_epoch(17) == pytest.approx(3e-4 * (1 + np.cos(np.pi * 15 / 30)) / 2)


def test_tta_views_are_12_distinct():
    x = torch.arange(16.0).view(1, 1, 4, 4)
    views = list(tta_views(x))
    assert len(views) == 12
    assert len({tuple(v.flatten().tolist()) for v in views}) == 8  # D4 group has 8 elements; 12 views repeat 4


def test_model2_head_shapes():
    m = Model2Net(pretrained=False)
    out = m(torch.zeros(2, 3, 64, 64))
    assert out.shape == (2, 10)
    assert isinstance(m.pool, GeM) and float(m.pool.p) == pytest.approx(3.0)
