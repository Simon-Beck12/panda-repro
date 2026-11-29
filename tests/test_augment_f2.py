import random

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from panda_repro.augment_f2 import HOLE, N_HOLES, N_PARAMS, apply_params, sample_params
from panda_repro.dataset_m2 import F2Dataset, M2Dataset, prepare_batch, worker_init_f2

SIDE = 256
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def reference_041(img, p):
    """albumentations 0.4.1 formulas in numpy on one float HWC image."""
    x = img.astype(np.float32)
    if p[0]:
        x = np.clip(x * np.float32(p[1]) + np.float32(p[2]), 0, 1)
    if p[3]:
        x = x.copy()
        for n in range(N_HOLES):
            x1, y1, x2, y2 = (int(v) for v in p[4 + 4 * n:8 + 4 * n])
            x[y1:y2, x1:x2] = 0
    return x


def make_cache(tmp_path, n=12):
    rng = np.random.default_rng(0)
    for mode in (0, 2):
        mm = np.lib.format.open_memmap(tmp_path / f"tiles_m2_mode{mode}.npy", mode="w+", dtype=np.uint8,
                                       shape=(n, SIDE, SIDE, 3))
        mm[:] = rng.integers(0, 256, (n, SIDE, SIDE, 3), dtype=np.uint8)
        mm.flush()
    return pd.DataFrame({"row": range(n), "isup": [i % 6 for i in range(n)], "gleason1": [3] * n})


@pytest.mark.parametrize("device", DEVICES)
def test_gpu_pixel_augmentation_matches_041_formula(device):
    rng = random.Random(0)
    imgs = np.random.default_rng(0).integers(0, 256, (24, SIDE, SIDE, 3), dtype=np.uint8)
    params = [sample_params(rng, SIDE, SIDE) for _ in imgs]
    assert {(p[0], p[3]) for p in params} == {(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)}
    x, _ = prepare_batch((torch.from_numpy(imgs), torch.zeros(len(imgs), 10), torch.tensor(params)), torch.device(device))
    for k, p in enumerate(params):
        ref = reference_041(imgs[k] / np.float32(255.0), p).transpose(2, 0, 1)
        assert np.abs(x[k].cpu().numpy() - ref).max() <= 1e-6
    assert float(x.min()) >= 0.0 and float(x.max()) <= 1.0


def test_hole_sampling_matches_041_loop():
    h, w = 300, 500
    got = None
    for s in range(50):
        p = sample_params(random.Random(s), h, w)
        if p[3]:
            got = (s, p)
            break
    s, p = got
    r = random.Random(s)
    if r.random() < 0.5:
        r.uniform(-0.2, 0.2); r.uniform(-0.2, 0.2)
    assert r.random() < 0.5
    for n in range(N_HOLES):
        y, x = r.randint(0, h), r.randint(0, w)
        exp = [np.clip(x - HOLE // 2, 0, w), np.clip(y - HOLE // 2, 0, h),
               np.clip(x + HOLE // 2, 0, w), np.clip(y + HOLE // 2, 0, h)]
        assert [int(v) for v in p[4 + 4 * n:8 + 4 * n]] == [int(v) for v in exp]


def test_holes_reach_the_border_and_probabilities():
    rng = random.Random(1)
    ps = [sample_params(rng, 1536, 1536) for _ in range(2000)]
    assert all(len(p) == N_PARAMS for p in ps)
    assert 0.45 < np.mean([p[0] for p in ps]) < 0.55 and 0.45 < np.mean([p[3] for p in ps]) < 0.55
    holes = np.array([p[4:] for p in ps if p[3]]).reshape(-1, 4)
    assert (holes[:, 2] - holes[:, 0] < HOLE).any()  # clipped at the border, unlike 2.x CoarseDropout
    assert holes.min() == 0 and holes.max() == 1536


def test_neutral_params_equal_plain_batch():
    x = torch.randint(0, 256, (3, 64, 64, 3), dtype=torch.uint8)
    y = torch.zeros(3, 10)
    neutral = torch.zeros(3, N_PARAMS)
    neutral[:, 1] = 1.0
    a, _ = prepare_batch((x, y), torch.device("cpu"))
    b, _ = prepare_batch((x, y, neutral), torch.device("cpu"))
    assert torch.equal(a, b)
    assert torch.equal(a, (x.float() / 255.0).permute(0, 3, 1, 2))


def epoch_batches(tmp_path, rows, seed, epochs=1):
    torch.manual_seed(seed)
    ds = F2Dataset(tmp_path, rows)
    dl = DataLoader(ds, batch_size=4, shuffle=True, num_workers=2, worker_init_fn=worker_init_f2)
    return [[tuple(t.clone() for t in b) for b in dl] for _ in range(epochs)]


def equal(e1, e2):
    return all(torch.equal(u, v) for b1, b2 in zip(e1, e2) for u, v in zip(b1, b2))


def test_loader_is_reproducible_and_varies_by_epoch_and_seed(tmp_path):
    rows = make_cache(tmp_path)
    a = epoch_batches(tmp_path, rows, 1222, epochs=2)
    b = epoch_batches(tmp_path, rows, 1222, epochs=2)
    c = epoch_batches(tmp_path, rows, 7)
    assert equal(a[0], b[0]) and equal(a[1], b[1])
    assert not equal(a[0], a[1]) and not equal(a[0], c[0])


def test_parameter_stream_is_not_the_albumentations_stream(tmp_path):
    ds = F2Dataset(tmp_path, make_cache(tmp_path))
    ds.seed(5)
    assert ds.rng.random() != ds.transform.py_random.random()


def test_final1_items_still_have_two_elements(tmp_path):
    ds = M2Dataset(tmp_path, make_cache(tmp_path))
    assert len(ds[0]) == 2
