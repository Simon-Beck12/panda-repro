import cv2
import numpy as np
import pandas as pd

from panda_repro.cache import build_cache, make_index, open_cache, verify_cache


def test_index_keeps_folds_order_and_flags_excluded():
    folds = pd.DataFrame({"image_id": list("abcdef"), "fold": [0, 1, 2, 3, 4, 0],
                          "provider": ["k"] * 6, "isup": [0] * 6})
    idx = make_index(folds, {"c"}, sample=4, seed=0)
    assert idx.row.tolist() == [0, 1, 2, 3]
    order = [folds.index[folds.image_id == i][0] for i in idx.image_id]
    assert order == sorted(order)  # sample keeps folds.csv order
    assert idx.excluded.tolist() == [i == "c" for i in idx.image_id]


def test_cache_roundtrip_is_pixel_exact(tmp_path):
    rng = np.random.default_rng(0)
    tiles = tmp_path / "tiles" / "mode0"
    tiles.mkdir(parents=True)
    ids = ["s0", "s1", "s2"]
    imgs = {i: rng.integers(0, 256, (1536, 1536, 3), dtype=np.uint8) for i in ids}
    for i, a in imgs.items():
        cv2.imwrite(str(tiles / f"{i}.png"), cv2.cvtColor(a, cv2.COLOR_RGB2BGR))
    folds = pd.DataFrame({"image_id": ids, "fold": [0, 1, 2], "provider": ["k"] * 3, "isup": [0, 1, 2]})
    idx = make_index(folds, set())
    build_cache(idx, tmp_path / "tiles", tmp_path, modes=(0,), workers=2, chunk=2)
    mm = open_cache(tmp_path, 0)
    assert mm.shape == (3, 1536, 1536, 3) and mm.dtype == np.uint8
    for r in idx.itertuples():
        assert (mm[r.row] == imgs[r.image_id]).all()  # RGB, same as source
    assert verify_cache(idx, tmp_path / "tiles", tmp_path, modes=(0,)).n_diff.sum() == 0
