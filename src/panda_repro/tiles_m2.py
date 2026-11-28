"""Model 2 (B1) mosaics: level 1, 192px x 64 tiles, column-major 8x8 (1536 x 1536), RGB.

Tile selection reuses scripts/make_tiles.py `select_tiles` unchanged (Model 1 code is not touched).
Only the arrangement differs: the original Model 2 concatenates with
`cv2.hconcat([cv2.vconcat(tiles[row]) for row in tile_shape])`, so tile k goes to
row k % 8, column k // 8 (column-major). See docs/model2_train_config.md.

`reference_mosaic` is an independent re-implementation of the original code path
(src/data_process/s07_simple_tile.py `get_tiles` + src/dataset.py `concat_imgs`) used only to verify
the cache.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import cv2
import numpy as np

TILE = 192
N_TILES = 64
GRID = 8
SIDE = TILE * GRID  # 1536
ROOT = Path(__file__).resolve().parents[2]


def _make_tiles():
    spec = importlib.util.spec_from_file_location("make_tiles", ROOT / "scripts" / "make_tiles.py")
    mt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mt)
    return mt


_MT = None


def make_tiles_module():
    global _MT
    if _MT is None:
        _MT = _make_tiles()
    return _MT


def mosaic_colmajor(tiles: np.ndarray) -> np.ndarray:
    """(64, t, t, 3) -> (8t, 8t, 3) with tile k at row k % 8, column k // 8."""
    n, t = len(tiles), tiles.shape[1]
    g = int(round(n ** 0.5))
    assert g * g == n
    # tiles reshaped as (col, row, t, t, 3) -> (row, t, col, t, 3)
    return tiles.reshape(g, g, t, t, 3).transpose(1, 2, 0, 3, 4).reshape(g * t, g * t, 3)


def build_mosaic(img_level1: np.ndarray, mode: int) -> tuple[np.ndarray, int, int]:
    """RGB level-1 image -> (column-major mosaic, n_info, n_info240) using Model 1's select_tiles."""
    tiles, n_info, n240 = make_tiles_module().select_tiles(img_level1, TILE, N_TILES, mode)
    return mosaic_colmajor(tiles), n_info, n240


def reference_mosaic(img: np.ndarray, mode: int, tile_size: int = TILE, n_tiles: int = N_TILES) -> np.ndarray:
    """Original Model 2 path: s07 get_tiles (pad with white tiles, then default argsort) + concat_imgs."""
    t_sz = tile_size
    h, w, _ = img.shape
    pad_h = (t_sz - h % t_sz) % t_sz + ((t_sz * mode) // 2)
    pad_w = (t_sz - w % t_sz) % t_sz + ((t_sz * mode) // 2)
    img2 = np.pad(img, [[pad_h // 2, pad_h - pad_h // 2], [pad_w // 2, pad_w - pad_w // 2], [0, 0]],
                  constant_values=255)
    img3 = img2.reshape(img2.shape[0] // t_sz, t_sz, img2.shape[1] // t_sz, t_sz, 3)
    img3 = img3.transpose(0, 2, 1, 3, 4).reshape(-1, t_sz, t_sz, 3)
    if len(img3) < n_tiles:
        img3 = np.pad(img3, [[0, n_tiles - len(img3)], [0, 0], [0, 0], [0, 0]], constant_values=255)
    idxs = np.argsort(img3.reshape(img3.shape[0], -1).sum(-1))[:n_tiles]
    tiles = img3[idxs]
    n = int(n_tiles ** 0.5)
    tile_shape = np.array(range(n_tiles)).reshape((n, n))
    return cv2.hconcat([cv2.vconcat(list(tiles[ts])) for ts in tile_shape])


def cache_path(cache_dir: Path, mode: int) -> Path:
    return Path(cache_dir) / f"tiles_m2_mode{mode}.npy"


def open_cache(cache_dir: Path, mode: int) -> np.ndarray:
    return np.load(cache_path(cache_dir, mode), mmap_mode="r")
