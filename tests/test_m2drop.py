import numpy as np
import pandas as pd
import torch

from panda_repro import aug_mask_viz as av
from panda_repro import dataset_m2drop as dd
from panda_repro.dataset_m2 import F2Dataset


def _rows(n_cancer, n_tissue, seed=0):
    """(cancer_row, tissue_row): n_tissue tissue tiles, the first n_cancer of them (in a random order) cancer tiles."""
    order = np.random.default_rng(seed).permutation(64)
    tissue = np.zeros(64, np.uint8)
    tissue[order[:n_tissue]] = 1
    cancer = np.zeros(64, np.uint8)
    cancer[order[:n_cancer]] = 1
    return cancer, tissue


def test_cancer_free_never_erases_cancer_tiles():
    rng = np.random.default_rng(0)
    for n_cancer, n_tissue in ((0, 64), (5, 40), (30, 50), (45, 50), (63, 64), (20, 20)):
        cancer, tissue = _rows(n_cancer, n_tissue, n_cancer)
        for _ in range(300):
            t = dd.choose_drop("cancer_free", cancer, tissue, rng)
            assert (cancer[t] == 0).all() and len(t) <= n_tissue - n_cancer and len(np.unique(t)) == len(t)
    cancer, tissue = _rows(20, 20)
    assert all(len(dd.choose_drop("cancer_free", cancer, tissue, rng)) == 0 for _ in range(50))   # never filled up


def test_background_tiles_never_erased():
    rng = np.random.default_rng(5)
    no_mask = np.full(64, dd.NO_MASK, np.uint8)
    for n_tissue in (0, 3, 10, 40, 64):
        cancer, tissue = _rows(min(5, n_tissue), n_tissue, n_tissue)
        for kind in dd.KINDS:
            for c in (cancer, no_mask):                    # with a mask, and without one (random over tissue tiles)
                for _ in range(200):
                    t = dd.choose_drop(kind, c, tissue, rng)
                    assert (tissue[t] == 1).all() and len(t) <= n_tissue
    _, tissue = _rows(0, 40, 1)
    assert set(dd.drop_candidates("cancer_free", no_mask, tissue)) == set(np.flatnonzero(tissue))  # no mask -> random
    img = (np.arange(1536)[:, None, None] % 200 + 30).repeat(1536, 1).repeat(3, 2).astype(np.uint8)
    img = dd.erase(img, np.array([7, 8]), 255)                                    # raw white tiles
    assert set(np.flatnonzero(~dd.image_tissue_tiles(img))) == {7, 8}             # image rule: mean >= 240 = background


def test_drop_count_rule_and_random_kind():
    rng = np.random.default_rng(1)
    cancer, tissue = _rows(10, 64)
    n = np.array([len(dd.choose_drop("random", cancer, tissue, rng)) for _ in range(17000)])
    counts = np.bincount(n, minlength=17)
    assert n.min() == 0 and n.max() == dd.MAX_DROP and len(counts) == 17
    assert np.abs(counts / len(n) - 1 / 17).max() < 0.01                               # uniform over 0..16
    t = np.concatenate([dd.choose_drop("random", cancer, tissue, rng) for _ in range(500)])
    assert (cancer[t] == 1).any()                                                      # random may hit cancer tiles


def test_erase_tile_positions_column_major():
    img = np.random.default_rng(2).integers(1, 256, (1536, 1536, 3)).astype(np.uint8)
    out = dd.erase(img, np.array([0, 9, 63]))
    ti, to = av.from_mosaic(img), av.from_mosaic(out)
    assert (to[[0, 9, 63]] == 0).all()
    keep = np.setdiff1d(np.arange(64), [0, 9, 63])
    assert np.array_equal(ti[keep], to[keep]) and (out[192:384, 192:384] == 0).all()     # tile 9 = row 1, col 1
    assert (img != 0).all()                                                             # input not modified


def _datasets(kind):
    rng = np.random.default_rng(3)
    raw = rng.integers(0, 256, (2, 1536, 1536, 3)).astype(np.uint8)
    c0, t0 = _rows(20, 50, 4)
    tc = np.stack([c0, np.full(64, dd.NO_MASK, np.uint8)])
    tt = np.stack([t0, _rows(0, 30, 6)[1]])
    rows = pd.DataFrame({"row": [0, 1], "isup": [3, 0], "gleason1": [4, 0], "provider": ["radboud", "radboud"]})
    d = dd.DropF2Dataset("unused", rows, kind=kind, mode_aug=True)
    d._mm = {0: raw, 2: raw[::-1].copy()}
    d._tc, d._tt = {0: tc, 2: tc}, {0: tt, 2: tt}
    f = F2Dataset("unused", rows, mode_aug=True)
    f._mm = d._mm
    return d, f, tc, tt


def _item(ds, k, s):
    np.random.seed(s)
    ds.seed(s)
    return ds[k]


def test_same_seed_same_tiles_and_dataset_candidates():
    for kind in dd.KINDS:
        d, _, tc, tt = _datasets(kind)
        seen = set()
        for k in (0, 1):
            for s in range(10):
                x1, y1, p1 = _item(d, k, s)
                mode1, t1 = d.last_drop
                x2, y2, p2 = _item(d, k, s)
                mode2, t2 = d.last_drop
                assert mode1 == mode2 and np.array_equal(t1, t2)
                assert torch.equal(x1, x2) and torch.equal(p1, p2) and torch.equal(y1, y2)
                assert (tt[k][t1] == 1).all()                                             # tissue tiles only
                if kind == "cancer_free" and k == 0:
                    assert (tc[0][t1] == 0).all()
                seen.add((k, tuple(t1)))
        assert len(seen) > 2                                                              # differs between seeds


def test_no_tiles_erased_equals_final2(monkeypatch):
    d, f, _, _ = _datasets("random")
    monkeypatch.setattr(dd, "choose_drop", lambda kind, c, t, rng: np.array([], dtype=int))
    for s in range(3):
        for k in (0, 1):
            a, b = _item(d, k, s), _item(f, k, s)
            assert all(torch.equal(u, v) for u, v in zip(a, b))
