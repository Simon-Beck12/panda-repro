import numpy as np
import pandas as pd
import pytest

from panda_repro.dataset import MosaicDataset, load_index, ordinal_label, split_fold, train_transform
from panda_repro.train_lib import lr_at_epoch, preds_from_logits


def make_cache(tmp_path, n=6, side=256):
    rng = np.random.default_rng(0)
    mm = np.lib.format.open_memmap(tmp_path / "tiles_mode0.npy", mode="w+", dtype=np.uint8, shape=(n, side, side, 3))
    imgs = rng.integers(0, 256, (n, side, side, 3), dtype=np.uint8)
    mm[:] = imgs
    mm.flush()
    idx = pd.DataFrame({"row": range(n), "image_id": [f"s{i}" for i in range(n)],
                        "fold": [0, 1, 0, 1, 0, 1], "provider": ["karolinska", "radboud"] * 3,
                        "isup": [0, 1, 2, 3, 4, 5], "excluded": [False, False, True, False, False, False]})
    idx.to_csv(tmp_path / "index.csv", index=False)
    return imgs, idx


def test_excluded_rows_are_dropped(tmp_path):
    make_cache(tmp_path)
    idx = load_index(tmp_path)
    assert "s2" not in set(idx.image_id) and len(idx) == 5
    tr, va = split_fold(tmp_path, 0)
    assert set(tr.image_id) | set(va.image_id) == {"s0", "s1", "s3", "s4", "s5"}
    assert (va.fold == 0).all() and (tr.fold != 0).all()


def test_dataset_refuses_excluded_rows(tmp_path):
    _, idx = make_cache(tmp_path)
    with pytest.raises(ValueError):
        MosaicDataset(tmp_path, idx)


def test_item_is_bgr_inverted_scaled(tmp_path):
    imgs, _ = make_cache(tmp_path)
    ds = MosaicDataset(tmp_path, load_index(tmp_path))
    x, y = ds[1]  # row 1 = s1, isup 1
    assert x.shape == (3, 256, 256) and str(x.dtype) == "torch.float32"
    expect = (255 - imgs[1][..., ::-1]).astype(np.float32).transpose(2, 0, 1) / 255
    assert np.allclose(x.numpy(), expect)
    assert y.tolist() == [1, 0, 0, 0, 0]


def test_ordinal_label_and_preds():
    assert ordinal_label(3).tolist() == [1, 1, 1, 0, 0]
    raw, pred = preds_from_logits(np.array([[10, 10, -10, -10, -10.0]]))
    assert pred.tolist() == [2] and abs(raw[0] - 2) < 1e-3


def test_train_transform_and_mixup_shapes(tmp_path):
    make_cache(tmp_path)
    ds = MosaicDataset(tmp_path, load_index(tmp_path), transform=train_transform(), mixup_p=1.0)
    x, y = ds[0]
    assert x.shape == (3, 256, 256) and 0 <= float(x.min()) and float(x.max()) <= 1
    assert y.shape == (5,) and 0 <= float(y.min()) and float(y.max()) <= 1


def test_lr_schedule_matches_warmup_cosine():
    assert lr_at_epoch(1) == pytest.approx(1e-5)
    assert lr_at_epoch(2) == pytest.approx(1e-4)
    assert lr_at_epoch(31) == pytest.approx(0.0, abs=1e-12)
    assert lr_at_epoch(16) == pytest.approx(1e-4 * (1 + np.cos(np.pi * 14 / 29)) / 2)
