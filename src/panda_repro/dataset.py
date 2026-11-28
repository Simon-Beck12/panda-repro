"""Model 1 training data: memmap mosaics -> preprocessed, augmented tensors.

Pipeline per item (see docs/model1_train_config.md):
  cache row (RGB uint8) -> BGR -> 255 - x (white background becomes 0) -> albumentations
  -> optional mixup (train only) -> float32 / 255 -> CHW tensor
Label: 5-dim ordinal vector, first `isup` entries are 1.
Rows with index.csv `excluded == True` are never used.
"""

from __future__ import annotations

from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from panda_repro.cache import open_cache

N_BINS = 5
MIXUP_P = 0.3


def train_transform() -> A.Compose:
    """Model 1 augmentation (albumentations 0.4.1 settings, written for 2.x)."""
    return A.Compose([
        A.ShiftScaleRotate(scale_limit=0.25, rotate_limit=180, border_mode=cv2.BORDER_REFLECT_101, p=0.5),
        A.OneOf([
            A.HueSaturationValue(hue_shift_limit=0.2, sat_shift_limit=0.2, val_shift_limit=0.2, p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        ], p=0.9),
        # Cutout(num_holes=36, max_h_size=128, max_w_size=128, fill_value=0) in 0.4.1
        A.CoarseDropout(num_holes_range=(36, 36), hole_height_range=(128, 128),
                        hole_width_range=(128, 128), fill=0, p=0.5),
        A.Transpose(p=0.5),
        A.VerticalFlip(p=0.5),
        A.HorizontalFlip(p=0.5),
    ])


def ordinal_label(isup: int) -> np.ndarray:
    y = np.zeros(N_BINS, np.float32)
    y[:int(isup)] = 1.0
    return y


def load_index(cache_dir: Path) -> pd.DataFrame:
    """index.csv without excluded rows."""
    idx = pd.read_csv(Path(cache_dir) / "index.csv")
    return idx[~idx.excluded].reset_index(drop=True)


def split_fold(cache_dir: Path, fold: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    idx = load_index(cache_dir)
    return (idx[idx.fold != fold].reset_index(drop=True),
            idx[idx.fold == fold].reset_index(drop=True))


def to_model_input(rgb: np.ndarray) -> np.ndarray:
    """RGB uint8 mosaic -> BGR, inverted uint8 (before augmentation)."""
    return 255 - np.ascontiguousarray(rgb[..., ::-1])


class MosaicDataset(Dataset):
    """Reads rows of data/cache/tiles_mode{m}.npy listed in `rows` (a subset of index.csv)."""

    def __init__(self, cache_dir: Path, rows: pd.DataFrame, transform=None, mixup_p: float = 0.0,
                 mode: int = 0):
        if "excluded" in rows and rows.excluded.any():
            raise ValueError("excluded rows must not be passed to the dataset")
        self.cache_dir, self.mode = Path(cache_dir), mode
        self.rows = rows.reset_index(drop=True)
        self.transform, self.mixup_p = transform, mixup_p
        self._mm = None  # opened lazily in each worker

    def __len__(self):
        return len(self.rows)

    def _image(self, k: int) -> np.ndarray:
        if self._mm is None:
            self._mm = open_cache(self.cache_dir, self.mode)
        img = to_model_input(np.asarray(self._mm[int(self.rows.row[k])]))
        if self.transform is not None:
            img = self.transform(image=img)["image"]
        return img

    def __getitem__(self, k: int):
        img = self._image(k)
        label = ordinal_label(self.rows.isup[k])
        if self.transform is not None and self.mixup_p > 0 and np.random.rand() < self.mixup_p:
            j = np.random.randint(len(self.rows))  # original: random_integers(0, len) (off by one)
            img2 = self._image(j)
            gamma = np.random.beta(1, 1)
            img = (img * gamma + img2 * (1 - gamma)).astype(np.uint8)
            label = label * gamma + ordinal_label(self.rows.isup[j]) * (1 - gamma)
        x = torch.from_numpy(img.astype(np.float32).transpose(2, 0, 1) / 255.0)
        return x, torch.from_numpy(label.astype(np.float32))


def worker_init(worker_id: int):
    """Different numpy RNG stream per DataLoader worker (torch seeds python/torch, not numpy)."""
    s = torch.initial_seed() % 2**32
    np.random.seed((s + worker_id) % 2**32)
