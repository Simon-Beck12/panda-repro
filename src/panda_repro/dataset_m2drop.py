"""final_2 training data with tile dropout: some tissue tiles of the 64 mosaic tiles are erased before the geometric
transform.

Tables (one (64,) uint8 row per cache row, same order as data/cache/index.csv; tile k of the mosaic sits at row k % 8,
column k // 8, column-major, 192 px tiles):
  data/cache/tile_cancer_mode{0,2}.npy (scripts/build_tile_cancer.py): 1 = at least one cancer pixel in the level 1
      unified mask (notebook 23, aug_mask_viz.cancer_tiles), 0 = none, NO_MASK (255) = no usable mask (all 64 tiles)
  data/cache/tile_tissue_mode{0,2}.npy (scripts/build_tile_tissue.py): 1 = tissue tile, 0 = background tile.
      Slides with a usable mask: the notebook 23 rule, at least one benign or cancer pixel in the level 1 unified mask
      (tissue fraction > 0). Slides without a usable mask (missing or empty, 104): image rule, raw RGB tile mean < 240.

Dropout (per training image):
  k ~ uniform{0, ..., MAX_DROP} (the same rule for both kinds)
  random      : k tiles chosen without replacement from the tissue tiles
  cancer_free : k tiles from the tissue tiles without a cancer pixel; a slide without a usable mask -> random (tissue
                tiles by the image rule)
  If there are fewer candidates than k, only the candidates are erased (never filled up with other tiles).
Erased tiles are set to 0 in the inverted image (white before inversion), right after reading the cache and inverting,
before the geometric transform. The rest is the final_2 path (F2Dataset): mode choice (np.random, seeded per worker by
worker_init as in final_2), seeded geometric transform, seeded brightness / contrast + Cutout parameters on the GPU.
The dropout RNG is a numpy Generator seeded in seed() from the worker seed, like F2Dataset's parameter RNG.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from panda_repro import aug_mask_viz as av
from panda_repro import review_rad as rr
from panda_repro.augment_f2 import sample_params
from panda_repro.dataset_m2 import F2Dataset, label10
from panda_repro.tiles_m2 import N_TILES, TILE

GRID = 8
MAX_DROP = 16
NO_MASK = 255
TISSUE_MEAN = 240           # image rule: raw RGB tile mean below this = tissue (report.BLANK_MEAN)
KINDS = ("random", "cancer_free")


# ---------------------------------------------------------------- tables (scripts/build_tile_cancer.py, build_tile_tissue.py)
def _slide_mask_tiles(root: Path, image_id: str, provider: str, modes):
    """(status, {mode: (64, 192, 192) unified mask tiles} or None)."""
    img = av.read_level1(root / "data/train_images" / f"{image_id}.tiff")
    p = rr.mask_path(root, image_id)
    if not p.exists():
        return "missing", None
    m = av.read_level1(p)[..., 0]
    if m.shape != img.shape[:2]:
        return "shape_mismatch", None
    u = av.unify_mask(m, provider)
    if not (u > 0).any():
        return "empty", None
    out = {}
    for mode in modes:
        idx, pad = av.tile_indices(img, TILE, N_TILES, mode)
        out[mode] = av.cut_mask_tiles(u, idx, pad)
    return "ok", out


def slide_tile_cancer(root: Path, image_id: str, provider: str, modes=(0, 2)) -> tuple[str, dict]:
    """(status, {mode: (64,) uint8}) for one slide; rows are all NO_MASK unless status == 'ok'."""
    status, tiles = _slide_mask_tiles(root, image_id, provider, modes)
    if tiles is None:
        return status, {m: np.full(N_TILES, NO_MASK, np.uint8) for m in modes}
    return status, {m: av.cancer_tiles(av.to_mosaic(tiles[m])).astype(np.uint8) for m in modes}


def slide_mask_tissue(root: Path, image_id: str, provider: str, modes=(0, 2)) -> tuple[str, dict | None]:
    """(status, {mode: (64,) uint8 tissue flags by the notebook 23 mask rule}) or (status, None) without a usable mask."""
    status, tiles = _slide_mask_tiles(root, image_id, provider, modes)
    if tiles is None:
        return status, None
    return status, {m: (tiles[m].reshape(N_TILES, -1) > 0).any(axis=1).astype(np.uint8) for m in modes}


def image_tissue_tiles(mosaic_raw: np.ndarray) -> np.ndarray:
    """(64,) bool from a raw (not inverted) RGB mosaic: tile mean < TISSUE_MEAN (fallback rule without a mask)."""
    return av.from_mosaic(np.asarray(mosaic_raw)).reshape(N_TILES, -1).mean(axis=1) < TISSUE_MEAN


def tile_cancer_path(cache_dir: Path, mode: int) -> Path:
    return Path(cache_dir) / f"tile_cancer_mode{mode}.npy"


def tile_tissue_path(cache_dir: Path, mode: int) -> Path:
    return Path(cache_dir) / f"tile_tissue_mode{mode}.npy"


def open_tile_cancer(cache_dir: Path, mode: int) -> np.ndarray:
    return np.load(tile_cancer_path(cache_dir, mode), mmap_mode="r")


def open_tile_tissue(cache_dir: Path, mode: int) -> np.ndarray:
    return np.load(tile_tissue_path(cache_dir, mode), mmap_mode="r")


# ---------------------------------------------------------------- dropout
def drop_candidates(kind: str, cancer_row: np.ndarray, tissue_row: np.ndarray) -> np.ndarray:
    """Tile numbers that may be erased: tissue tiles (random, or no usable mask), tissue tiles without cancer
    (cancer_free)."""
    if kind not in KINDS:
        raise ValueError(kind)
    tissue = np.asarray(tissue_row) == 1
    if kind == "random" or (np.asarray(cancer_row) == NO_MASK).all():
        return np.flatnonzero(tissue)
    return np.flatnonzero(tissue & (np.asarray(cancer_row) == 0))


def choose_drop(kind: str, cancer_row: np.ndarray, tissue_row: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Sorted tile numbers to erase: k ~ uniform{0..MAX_DROP}, then min(k, candidates) tiles without replacement."""
    k = int(rng.integers(0, MAX_DROP + 1))
    cand = drop_candidates(kind, cancer_row, tissue_row)
    return np.sort(rng.choice(cand, size=min(k, len(cand)), replace=False))


def erase(img: np.ndarray, tiles: np.ndarray, value: int = 0) -> np.ndarray:
    """Copy of a (1536, 1536, C) mosaic with the given tiles set to value."""
    out = img.copy()
    t = img.shape[0] // GRID
    for k in tiles:
        r, c = int(k) % GRID, int(k) // GRID
        out[r * t:(r + 1) * t, c * t:(c + 1) * t] = value
    return out


class DropF2Dataset(F2Dataset):
    """final_2 items (image, label10, pixel-augmentation parameters) with tile dropout before the geometric transform.
    last_drop holds (mode, erased tiles) of the last item (for tests and figures; not used in training)."""

    def __init__(self, cache_dir: Path, rows: pd.DataFrame, kind: str, mode_aug: bool = True):
        if kind not in KINDS:
            raise ValueError(kind)
        super().__init__(cache_dir, rows, mode_aug=mode_aug)
        self.kind = kind
        self.drop_rng = np.random.default_rng()
        self._tc, self._tt = {}, {}
        self.last_drop = None

    def seed(self, s: int):
        super().seed(s)
        self.drop_rng = np.random.default_rng(np.random.SeedSequence([int(s), 2]))

    def _tables(self, mode):
        if mode not in self._tc:
            self._tc[mode] = open_tile_cancer(self.cache_dir, mode)
            self._tt[mode] = open_tile_tissue(self.cache_dir, mode)
        return self._tc[mode], self._tt[mode]

    def __getitem__(self, k: int):
        mode = 2 if (self.mode_aug and np.random.rand() < 0.5) else self.fixed_mode
        r = int(self.rows.row[k])
        img = 255 - np.asarray(self._mmap(mode)[r])
        tc, tt = self._tables(mode)
        tiles = choose_drop(self.kind, np.asarray(tc[r]), np.asarray(tt[r]), self.drop_rng)
        img = erase(img, tiles, 0)
        self.last_drop = (mode, tiles)
        img = self.transform(image=img)["image"]
        y = label10(self.rows.isup[k], self.rows.gleason1[k])
        x = torch.from_numpy(np.ascontiguousarray(img))
        params = sample_params(self.rng, x.shape[0], x.shape[1])
        return x, torch.from_numpy(y), torch.tensor(params, dtype=torch.float32)
