"""Model 2 (B1) training data (final_1 / final_2). Model 1 code (dataset.py) is not changed.

Original order (src/dataset.py 266-273, factory.py 51): RGB tiles -> float32 -> 255 - x -> / 255 -> augment
(float) -> ToTensorV2. Here, to keep the worker -> main transfer small (uint8, see notebook 07), the worker
returns the inverted image as uint8 after augmentation and the GPU does / 255:
  worker: cache row (RGB uint8, column-major 192x64) -> 255 - x -> albumentations (uint8) -> uint8 HWC
  GPU   : `prepare_batch` -> float32 / 255 -> NCHW
Flips / transposes / 90-degree rotations are exact; interpolating augmentations (ShiftScaleRotate,
Elastic/Grid/Optical distortion, brightness/contrast) round to uint8, at most 0.5/255 per pixel versus
augmenting the float image.
"""

from __future__ import annotations

import random
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from panda_repro.augment_f2 import apply_params, geometric_transform, sample_params
from panda_repro.dataset import load_index, worker_init
from panda_repro.tiles_m2 import open_cache

N_OUT = 10
REFLECT = cv2.BORDER_REFLECT_101  # albumentations 0.4.1 default border for these transforms


def final1_transform() -> A.Compose:
    """final_1.yaml 67-100 with substitute A: alpha_affine=3.6 and shift_limit=0.1 do not exist in 2.x."""
    return A.Compose([
        A.Transpose(p=0.5),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.05, rotate_limit=10, border_mode=REFLECT, p=0.5),
        A.OneOf([
            A.ElasticTransform(alpha=120, sigma=6, border_mode=REFLECT),   # alpha_affine=3.6 dropped
            A.GridDistortion(border_mode=REFLECT),
            A.OpticalDistortion(distort_limit=0.1, border_mode=REFLECT),   # shift_limit=0.1 dropped
        ], p=0.5),
    ])


def final2_transform() -> A.Compose:
    """Not used for training: first uint8-only version (CoarseDropout hole positions differ from 0.4.1 Cutout).
    final_2 training uses F2Dataset + augment_f2."""
    return A.Compose([
        A.Transpose(p=0.5),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.ShiftScaleRotate(rotate_limit=10, border_mode=REFLECT, p=0.5),  # shift .0625, scale .1 defaults
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.CoarseDropout(num_holes_range=(36, 36), hole_height_range=(128, 128),
                        hole_width_range=(128, 128), fill=0, p=0.5),
    ])


def gleason_first(score: str) -> int:
    return 0 if score == "negative" else int(score.split("+")[0])


def label10(isup: int, gleason1: int) -> np.ndarray:
    y = np.zeros(N_OUT, np.float32)
    y[:int(isup)] = 1.0
    y[5:5 + int(gleason1)] = 1.0
    return y


def load_rows(cache_dir: Path, train_csv: Path) -> pd.DataFrame:
    """index.csv without excluded rows, plus gleason_score / gleason1 from train.csv."""
    idx = load_index(cache_dir)
    tr = pd.read_csv(train_csv, usecols=["image_id", "gleason_score"])
    rows = idx.merge(tr, on="image_id", how="left", validate="one_to_one")
    assert rows.gleason_score.notna().all()
    rows["gleason1"] = rows.gleason_score.map(gleason_first)
    return rows


def split_fold(rows: pd.DataFrame, fold: int):
    return (rows[rows.fold != fold].reset_index(drop=True), rows[rows.fold == fold].reset_index(drop=True))


class M2Dataset(Dataset):
    """mode_aug: train-time 50% mode 2 (original `mode_aug: True`); valid uses mode 0 only."""

    def __init__(self, cache_dir: Path, rows: pd.DataFrame, transform=None, mode_aug: bool = False,
                 fixed_mode: int = 0):
        if "excluded" in rows and rows.excluded.any():
            raise ValueError("excluded rows must not be passed to the dataset")
        self.cache_dir, self.rows = Path(cache_dir), rows.reset_index(drop=True)
        self.transform, self.mode_aug, self.fixed_mode = transform, mode_aug, fixed_mode
        self._mm = {}

    def __len__(self):
        return len(self.rows)

    def _mmap(self, mode):
        if mode not in self._mm:
            self._mm[mode] = open_cache(self.cache_dir, mode)
        return self._mm[mode]

    def __getitem__(self, k: int):
        mode = 2 if (self.mode_aug and np.random.rand() < 0.5) else self.fixed_mode
        img = 255 - np.asarray(self._mmap(mode)[int(self.rows.row[k])])
        if self.transform is not None:
            img = self.transform(image=img)["image"]
        y = label10(self.rows.isup[k], self.rows.gleason1[k])
        return torch.from_numpy(np.ascontiguousarray(img)), torch.from_numpy(y)


class F2Dataset(M2Dataset):
    """final_2 training items: (geometrically augmented uint8 image, label10, pixel-augmentation parameters)."""

    def __init__(self, cache_dir: Path, rows: pd.DataFrame, mode_aug: bool = True):
        super().__init__(cache_dir, rows, transform=geometric_transform(), mode_aug=mode_aug)
        self.rng = random.Random()

    def seed(self, s: int):
        """Fix the augmentation RNGs. The parameter RNG gets a derived seed so that it does not repeat the
        stream albumentations draws from the same seed."""
        self.transform.set_random_seed(int(s))
        self.rng.seed(int(np.random.SeedSequence([int(s), 1]).generate_state(1)[0]))

    def __getitem__(self, k: int):
        x, y = super().__getitem__(k)
        params = sample_params(self.rng, x.shape[0], x.shape[1])
        return x, y, torch.tensor(params, dtype=torch.float32)


def worker_init_f2(worker_id: int):
    """worker_init + augmentation RNGs fixed from torch.initial_seed() (differs per worker and per epoch)."""
    worker_init(worker_id)
    torch.utils.data.get_worker_info().dataset.seed(torch.initial_seed() % 2**32)


def prepare_batch(batch, device, channels_last: bool = False):
    """uint8 NHWC -> float32 / 255 NCHW (contiguous, or channels_last memory format if requested).
    A third element (F2Dataset) holds pixel-augmentation parameters, applied to the float image."""
    x, y = batch[0], batch[1]
    x = x.to(device, non_blocking=True).float().div_(255.0)
    if len(batch) == 3:
        x = apply_params(x, batch[2])
    x = x.permute(0, 3, 1, 2)
    x = x.contiguous(memory_format=torch.channels_last) if channels_last else x.contiguous()
    return x, y.to(device, non_blocking=True)
