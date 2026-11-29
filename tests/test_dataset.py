import numpy as np
import pandas as pd
import pytest

import torch

from panda_repro.dataset import (MosaicDataset, collate_mix, load_index, ordinal_label, prepare_batch,
                                 split_fold, to_model_input, train_transform)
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


def test_item_is_bgr_inverted_uint8(tmp_path):
    imgs, _ = make_cache(tmp_path)
    ds = MosaicDataset(tmp_path, load_index(tmp_path))
    img, y, img2, y2, lam = ds[1]  # row 1 = s1, isup 1
    assert img.shape == (256, 256, 3) and img.dtype == torch.uint8
    assert (img.numpy() == 255 - imgs[1][..., ::-1]).all()
    assert y.tolist() == [1, 0, 0, 0, 0] and img2 is None and y2 is None and lam == 1.0


def reference_pipeline(a_rgb, b_rgb, lam, transform_a, transform_b):
    """Original order in float64: BGR -> 255 - x -> augment -> mixup -> / 255 -> CHW."""
    a = transform_a(to_model_input(a_rgb)).astype(np.float64)
    if b_rgb is None:
        x = a
    else:
        b = transform_b(to_model_input(b_rgb)).astype(np.float64)
        x = a * lam + b * (1 - lam)
    return (x / 255.0).transpose(2, 0, 1)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_gpu_mixup_matches_reference_order(tmp_path, device):
    """uint8 items + prepare_batch == float reference of the original order (max abs diff <= 1e-6)."""
    imgs, _ = make_cache(tmp_path)
    rng = np.random.default_rng(0)
    flip = lambda x: x[:, ::-1]  # deterministic stand-ins for the two augmentations
    rot = lambda x: np.rot90(x).copy()
    lams = [0.0, 0.37, 0.999, 1.0]
    items, refs = [], []
    for n, lam in enumerate(lams):
        a, b = imgs[n], imgs[(n + 2) % len(imgs)]
        ta = torch.from_numpy(np.ascontiguousarray(flip(to_model_input(a))))
        tb = torch.from_numpy(np.ascontiguousarray(rot(to_model_input(b))))
        ya, yb = ordinal_label(n), ordinal_label(5 - n)
        if n == 3:  # one item without mixup
            items.append((ta, torch.from_numpy(ya), None, None, 1.0))
            refs.append((reference_pipeline(a, None, 1.0, flip, rot), ya))
        else:
            items.append((ta, torch.from_numpy(ya), tb, torch.from_numpy(yb), lam))
            refs.append((reference_pipeline(a, b, lam, flip, rot), ya * lam + yb * (1 - lam)))
    x, y = prepare_batch(collate_mix(items), torch.device(device))
    assert x.shape == (4, 3, 256, 256) and x.dtype == torch.float32
    for k, (rx, ry) in enumerate(refs):
        assert np.abs(x[k].cpu().numpy() - rx).max() <= 1e-6
        assert np.abs(y[k].cpu().numpy() - ry).max() <= 1e-6


def test_collate_sends_second_image_only_for_mixed(tmp_path):
    make_cache(tmp_path)
    ds = MosaicDataset(tmp_path, load_index(tmp_path), transform=train_transform(), mixup_p=1.0)
    b = collate_mix([ds[0], ds[1]])
    assert b["x1"].shape == (2, 256, 256, 3) and b["x2"].shape[0] == 2 and len(b["lam"]) == 2
    ds0 = MosaicDataset(tmp_path, load_index(tmp_path))
    b0 = collate_mix([ds0[0], ds0[1]])
    assert b0["x2"].shape[0] == 0 and len(b0["mix_idx"]) == 0


def test_ordinal_label_and_preds():
    assert ordinal_label(3).tolist() == [1, 1, 1, 0, 0]
    raw, pred = preds_from_logits(np.array([[10, 10, -10, -10, -10.0]]))
    assert pred.tolist() == [2] and abs(raw[0] - 2) < 1e-3


def test_train_transform_and_mixup_shapes(tmp_path):
    make_cache(tmp_path)
    ds = MosaicDataset(tmp_path, load_index(tmp_path), transform=train_transform(), mixup_p=1.0)
    x, y = prepare_batch(collate_mix([ds[0], ds[3]]), torch.device("cpu"))
    assert x.shape == (2, 3, 256, 256) and 0 <= float(x.min()) and float(x.max()) <= 1
    assert y.shape == (2, 5) and 0 <= float(y.min()) and float(y.max()) <= 1


def test_lr_schedule_matches_warmup_cosine():
    assert lr_at_epoch(1) == pytest.approx(1e-5)
    assert lr_at_epoch(2) == pytest.approx(1e-4)
    assert lr_at_epoch(31) == pytest.approx(0.0, abs=1e-12)
    assert lr_at_epoch(16) == pytest.approx(1e-4 * (1 + np.cos(np.pi * 14 / 29)) / 2)


def test_split_fold_drop_ids(tmp_path):
    make_cache(tmp_path)
    tr0, va0 = split_fold(tmp_path, 0)
    tr1, va1 = split_fold(tmp_path, 0, None)
    assert tr0.equals(tr1) and va0.equals(va1)  # default unchanged
    tr, va = split_fold(tmp_path, 0, {"s0", "s1"})
    assert "s0" not in set(va.image_id) and "s1" not in set(tr.image_id)
    assert len(tr) + len(va) == len(tr0) + len(va0) - 2
