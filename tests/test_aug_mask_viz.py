import numpy as np

from panda_repro import aug_mask_viz as av
from panda_repro.tiles_m2 import make_tiles_module


def _img(seed=0, h=150, w=170):
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 255, np.uint8)
    img[20:120, 30:150] = rng.integers(0, 256, (100, 120, 3), dtype=np.uint8)
    img[60:70, 40:60] = 255          # equal sums -> ties resolved by the stable sort
    return img


def test_tile_indices_match_select_tiles():
    st = make_tiles_module().select_tiles
    for mode in (0, 2):
        for n in (16, 400):          # 400 > grid cells: select_tiles pads with white tiles
            img = _img(mode)
            ref, _, _ = st(img, 16, n, mode)
            idx, pad = av.tile_indices(img, 16, n, mode)
            assert np.array_equal(av.cut_image_tiles(img, idx, pad, 16, n), ref)
            # the mask cut at the same places follows the image (mask = 1 where the image is not white)
            m = (img.min(axis=2) < 255).astype(np.uint8)
            mt = av.cut_mask_tiles(m, idx, pad, 16, n)
            assert np.array_equal(mt, (ref.min(axis=3) < 255).astype(np.uint8))


def _mosaic(seed=0, t=8):
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, (8 * t, 8 * t, 3), dtype=np.uint8)
    mask = rng.integers(0, 3, (8 * t, 8 * t), dtype=np.uint8)
    return img, mask


def _tile_keys(img, mask):
    """Rotation / flip invariant key per tile: sorted pixels of image and mask."""
    ti, tm = av.from_mosaic(img), av.from_mosaic(mask)
    return sorted((np.sort(a.ravel()).tobytes(), np.sort(b.ravel()).tobytes()) for a, b in zip(ti, tm))


def test_shuffle_keeps_tiles_and_is_seeded():
    img, mask = _mosaic()
    a = av.shuffle_tiles(img, mask, np.random.default_rng(42))
    b = av.shuffle_tiles(img, mask, np.random.default_rng(42))
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert not np.array_equal(a[0], img)
    assert _tile_keys(a[0], a[1]) == _tile_keys(img, mask)
    # image and mask got the same transform: new tile j is dihedral(old tile perm[j], ops[j]) for both
    ti, tm, ni, nm = av.from_mosaic(img), av.from_mosaic(mask), av.from_mosaic(a[0]), av.from_mosaic(a[1])
    for j, (p, o) in enumerate(zip(a[2], a[3])):
        assert np.array_equal(ni[j], av._dihedral(ti[p], o)) and np.array_equal(nm[j], av._dihedral(tm[p], o))
    assert np.array_equal(av.to_mosaic(av.from_mosaic(img)), img)


def test_cancer_free_erase_never_touches_cancer_tiles():
    img, _ = _mosaic(1)
    mask = np.ones((64, 64), np.uint8)
    tm = av.from_mosaic(mask)
    tm[[3, 10, 41]] = 2
    mask = av.to_mosaic(tm)
    for s in range(50):
        oi, om, er = av.erase_tiles(img, mask, 16, np.random.default_rng(s), cancer_free_only=True)
        assert len(er) == 16 and not set(er) & {3, 10, 41}
        assert av.cancer_tiles(om).sum() == 3
        assert (av.from_mosaic(oi)[er] == 255).all() and (av.from_mosaic(om)[er] == 0).all()
    # fewer candidates than k: every cancer-free tile is erased, no cancer tile
    tm[:] = 2
    tm[[0, 5]] = 1
    _, _, er = av.erase_tiles(img, av.to_mosaic(tm), 16, np.random.default_rng(0), cancer_free_only=True)
    assert list(er) == [0, 5]
    # the simulation matches the exact hypergeometric value roughly
    c = np.zeros(64, bool)
    c[[1, 2]] = True
    assert abs(av.p_all_cancer_erased(c, 16, 4000, np.random.default_rng(0)) - av.p_all_cancer_erased_exact(2)) < 0.02


def test_downsample_mask_size_and_majority():
    m = np.zeros((96, 96), np.uint8)
    m[:2, :2] = 2                    # 96 -> 48: 2 x 2 blocks; block (0, 0) is all 2
    d = av.downsample_mask(m, size=48)
    assert d.shape == (48, 48) and d[0, 0] == 2 and d[0, 1] == 0
    m = np.zeros((1536, 1536), np.uint8)
    m[:32, :32] = 1
    m[:20, :32] = 2                  # 640 of 1024 pixels are 2 -> 2
    m[32:64, :32] = 1
    m[32:44, :32] = 2                # 384 of 1024 -> 1
    m[64:96, :16] = 1
    m[64:96, 16:32] = 2              # tie 512 / 512 -> smaller value 1
    d = av.downsample_mask(m)
    assert d.shape == (48, 48) and (d[0, 0], d[1, 0], d[2, 0], d[0, 1]) == (2, 1, 1, 0)


def test_unify_mask():
    assert list(av.unify_mask(np.arange(6, dtype=np.uint8), "radboud")) == [0, 1, 1, 2, 2, 2]
    assert list(av.unify_mask(np.arange(3, dtype=np.uint8), "karolinska")) == [0, 1, 2]
