import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "make_tiles", Path(__file__).resolve().parents[1] / "scripts" / "make_tiles.py"
)
mt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mt)


def test_small_image_is_padded_with_white_tiles():
    img = np.full((300, 300, 3), 255, np.uint8)
    img[10:50, 10:50] = 0  # one dark patch
    tiles, n_info, _ = mt.select_tiles(img, tile=256, n_tiles=36, mode=0)
    assert tiles.shape == (36, 256, 256, 3)
    assert n_info == 1
    assert tiles[0].min() == 0  # darkest tile first
    assert (tiles[1:] == 255).all()


def test_mode2_shifts_grid_by_half_tile():
    img = np.full((512, 512, 3), 255, np.uint8)
    img[256 - 8 : 256 + 8, 256 - 8 : 256 + 8] = 0  # patch on the mode-0 grid corner
    _, n0, _ = mt.select_tiles(img, 256, 36, mode=0)
    _, n2, _ = mt.select_tiles(img, 256, 36, mode=2)
    assert n0 == 4  # patch split over 4 tiles
    assert n2 == 1  # half-tile shift puts it inside one tile


def test_mosaic_is_row_major_1536():
    tiles = np.stack([np.full((256, 256, 3), i, np.uint8) for i in range(36)])
    m = mt.mosaic(tiles)
    assert m.shape == (1536, 1536, 3)
    assert m[0, 256, 0] == 1  # second tile is to the right of the first
    assert m[256, 0, 0] == 6  # seventh tile starts the second row


def test_blank240_counts_near_white_as_blank():
    img = np.full((512, 512, 3), 255, np.uint8)
    img[:256, :256] = 245  # near-white background tile (mean 245 >= 240)
    img[256:, 256:] = 100  # real tissue tile
    _, n_info, n_info240 = mt.select_tiles(img, 256, 36, mode=0)
    assert n_info == 2
    assert n_info240 == 1


def test_tiles_are_sorted_darkest_first_and_keep_top36():
    rng = np.random.default_rng(0)
    img = np.full((256 * 7, 256 * 7, 3), 255, np.uint8)  # 49 tiles
    levels = rng.permutation(np.arange(0, 245, 5))[:49].astype(np.uint8)
    for k, v in enumerate(levels):
        r, c = divmod(k, 7)
        img[r * 256:(r + 1) * 256, c * 256:(c + 1) * 256] = v
    tiles, n_info, _ = mt.select_tiles(img, 256, 36, mode=0)
    means = tiles.reshape(36, -1).mean(1)
    assert n_info == 49
    assert (np.diff(means) >= 0).all()  # ascending pixel sum
    assert means[-1] == np.sort(levels)[35]  # the 36 darkest are kept


def test_png_roundtrip_is_lossless(tmp_path):
    import cv2

    rng = np.random.default_rng(1)
    m = rng.integers(0, 256, (1536, 1536, 3), dtype=np.uint8)
    p = tmp_path / "m.png"
    cv2.imwrite(str(p), cv2.cvtColor(m, cv2.COLOR_RGB2BGR))
    back = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
    assert (back == m).all()
