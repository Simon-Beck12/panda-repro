"""final_2 training data with a 48 x 48 segmentation target (background / benign / cancer) per mosaic.

Target maps: data/cache/mask48_mode{0,2}.npy (scripts/build_mask48.py), one 48 x 48 uint8 map per cache row, built with
the notebook 23 functions (aug_mask_viz): the level 1 mask is cut at the same tiles as the Model 2 mosaic, unified
(0 background, 1 benign, 2 cancer) and reduced to 48 x 48 by the most frequent value of each 32 x 32 cell.
IGNORE (255) marks cells left out of the loss:
  - the whole map of a slide without a usable mask (no file, empty, or size different from the image)
  - cells whose image is tissue (raw RGB cell mean < 240, i.e. inverted mean > 15) but whose mask is 0
  - cells at least half covered by Cutout holes
The image path is the final_2 one (F2Dataset): mode choice, 255 - x, the seeded geometric transform, then the seeded
brightness / contrast + Cutout parameters applied on the GPU. The geometric transform is applied to the image and to
the target together: the target is enlarged to 1536 x 1536 (nearest), transformed as an albumentations mask, and reduced
again by the most frequent value per 32 x 32 cell.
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
from panda_repro.tiles_m2 import N_TILES, SIDE, TILE

SEG = 48
CELL = SIDE // SEG          # 32
IGNORE = 255
TISSUE_MEAN = 240           # raw RGB cell mean below this = tissue
CUTOUT_FRAC = 0.5           # cells at least this much covered by Cutout are ignored
CENTER = {"radboud": 0, "karolinska": 1}


# ---------------------------------------------------------------- building the target maps (scripts/build_mask48.py)
def slide_mask48(root: Path, image_id: str, provider: str, modes=(0, 2)) -> tuple[str, dict]:
    """(status, {mode: 48 x 48 uint8}) for one slide; maps are all IGNORE unless status == 'ok'."""
    img = av.read_level1(root / "data/train_images" / f"{image_id}.tiff")
    full = {m: np.full((SEG, SEG), IGNORE, np.uint8) for m in modes}
    p = rr.mask_path(root, image_id)
    if not p.exists():
        return "missing", full
    m = av.read_level1(p)[..., 0]
    if m.shape != img.shape[:2]:
        return "shape_mismatch", full
    u = av.unify_mask(m, provider)
    if not (u > 0).any():
        return "empty", full
    out = {}
    for mode in modes:
        idx, pad = av.tile_indices(img, TILE, N_TILES, mode)
        out[mode] = av.downsample_mask(av.to_mosaic(av.cut_mask_tiles(u, idx, pad)), SEG)
    return "ok", out


def mask48_path(cache_dir: Path, mode: int) -> Path:
    return Path(cache_dir) / f"mask48_mode{mode}.npy"


def open_mask48(cache_dir: Path, mode: int) -> np.ndarray:
    return np.load(mask48_path(cache_dir, mode), mmap_mode="r")


# ---------------------------------------------------------------- target processing
def enlarge(m48: np.ndarray) -> np.ndarray:
    return np.repeat(np.repeat(m48, CELL, axis=0), CELL, axis=1)


def cell_mean(img: np.ndarray) -> np.ndarray:
    """(1536, 1536, 3) uint8 -> (48, 48) mean per cell."""
    return img.reshape(SEG, CELL, SEG, CELL, -1).mean(axis=(1, 3, 4))


def ignore_tissue_without_mask(target: np.ndarray, img_inverted: np.ndarray) -> np.ndarray:
    """Cells that are tissue in the (inverted) image but background (0) in the mask -> IGNORE."""
    t = target.copy()
    t[(t == 0) & (cell_mean(img_inverted) > 255 - TISSUE_MEAN)] = IGNORE
    return t


def cutout_cells(params, size: int = SIDE) -> np.ndarray:
    """(48, 48) bool: cells at least CUTOUT_FRAC covered by the Cutout holes of augment_f2 parameters."""
    if not params[3]:
        return np.zeros((SEG, SEG), bool)
    cover = np.zeros((size, size), bool)
    for n in range(36):
        x1, y1, x2, y2 = (int(v) for v in params[4 + 4 * n:8 + 4 * n])
        cover[y1:y2, x1:x2] = True
    return cover.reshape(SEG, CELL, SEG, CELL).mean(axis=(1, 3)) >= CUTOUT_FRAC


class SegF2Dataset(F2Dataset):
    """final_2 items plus the 48 x 48 target and the center id: (uint8 image, label10, params, target, center)."""

    def __init__(self, cache_dir: Path, rows: pd.DataFrame, mode_aug: bool = True):
        super().__init__(cache_dir, rows, mode_aug=mode_aug)
        self._m48 = {}

    def _mask48(self, mode):
        if mode not in self._m48:
            self._m48[mode] = open_mask48(self.cache_dir, mode)
        return self._m48[mode]

    def __getitem__(self, k: int):
        # same draw order as F2Dataset: mode (np.random), geometric transform, then pixel parameters (self.rng)
        mode = 2 if (self.mode_aug and np.random.rand() < 0.5) else self.fixed_mode
        row = int(self.rows.row[k])
        img = 255 - np.asarray(self._mmap(mode)[row])
        m48 = np.asarray(self._mask48(mode)[row])
        if (m48 == IGNORE).all():
            img = self.transform(image=img)["image"]
            target = m48.copy()
        else:
            o = self.transform(image=img, mask=enlarge(m48))
            img = o["image"]
            target = ignore_tissue_without_mask(av.downsample_mask(o["mask"], SEG), img)
        params = sample_params(self.rng, img.shape[0], img.shape[1])
        target[cutout_cells(params, img.shape[0])] = IGNORE
        y = label10(self.rows.isup[k], self.rows.gleason1[k])
        return (torch.from_numpy(np.ascontiguousarray(img)), torch.from_numpy(y), torch.tensor(params, dtype=torch.float32),
                torch.from_numpy(target), torch.tensor(CENTER[self.rows.provider[k]]))
