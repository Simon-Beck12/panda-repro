"""Model 1 training data: memmap mosaics -> preprocessed, augmented tensors.

Pipeline (see docs/model1_train_config.md):
  worker: cache row (RGB uint8) -> BGR -> 255 - x (white background becomes 0) -> albumentations
          -> uint8 HWC item; for mixup (train only, p=0.3) also a second augmented image and lambda
  GPU   : `prepare_batch` -> float32, mixup lam*a + (1-lam)*b in float32 -> / 255 -> NCHW
Workers return uint8 (7 MB/image) instead of float32 (28 MB/image): the float32 transfer from
workers to the main process limited throughput (outputs/diag_dataset_ipc.csv).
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


def load_remove_ids(path: Path | None) -> set:
    """image_ids of a noise-removal list (csv with an image_id column); empty set if path is None."""
    return set() if path is None else set(pd.read_csv(path).image_id)


def split_fold(cache_dir: Path, fold: int, drop_ids: set | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(train rows, valid rows) of a fold. drop_ids (e.g. a noise-removal list) leave both train and valid,
    as in the original, where removed slides are dropped from the training CSV itself."""
    idx = load_index(cache_dir)
    if drop_ids:
        idx = idx[~idx.image_id.isin(drop_ids)]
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
        """(img uint8 HWC, label, img2 or None, label2 or None, lam). img2 is set only for mixup."""
        img = torch.from_numpy(np.ascontiguousarray(self._image(k)))
        label = torch.from_numpy(ordinal_label(self.rows.isup[k]))
        if self.transform is not None and self.mixup_p > 0 and np.random.rand() < self.mixup_p:
            j = np.random.randint(len(self.rows))  # original: random_integers(0, len) (off by one)
            img2 = torch.from_numpy(np.ascontiguousarray(self._image(j)))
            lam = float(np.random.beta(1, 1))
            return img, label, img2, torch.from_numpy(ordinal_label(self.rows.isup[j])), lam
        return img, label, None, None, 1.0


def collate_mix(batch) -> dict:
    """Stack uint8 images; second images only for the mixed items (keeps transfer small)."""
    x1 = torch.stack([b[0] for b in batch])
    y1 = torch.stack([b[1] for b in batch])
    mix = [i for i, b in enumerate(batch) if b[2] is not None]
    if mix:
        x2 = torch.stack([batch[i][2] for i in mix])
        y2 = torch.stack([batch[i][3] for i in mix])
    else:
        x2 = x1.new_empty((0,) + tuple(x1.shape[1:]))
        y2 = y1.new_empty((0, y1.shape[1]))
    return {"x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "mix_idx": torch.tensor(mix, dtype=torch.long),
            "lam": torch.tensor([batch[i][4] for i in mix], dtype=torch.float32)}


def prepare_batch(batch: dict, device) -> tuple[torch.Tensor, torch.Tensor]:
    """On `device`: uint8 -> float32, mixup in float32, / 255, NHWC -> NCHW. Returns (x, y)."""
    x = batch["x1"].to(device, non_blocking=True).float()
    y = batch["y1"].to(device, non_blocking=True).clone()
    if len(batch["mix_idx"]):
        idx = batch["mix_idx"].to(device, non_blocking=True)
        lam = batch["lam"].to(device, non_blocking=True)
        x2 = batch["x2"].to(device, non_blocking=True).float()
        x[idx] = x[idx] * lam.view(-1, 1, 1, 1) + x2 * (1 - lam.view(-1, 1, 1, 1))
        y[idx] = y[idx] * lam.view(-1, 1) + batch["y2"].to(device, non_blocking=True) * (1 - lam.view(-1, 1))
    return (x / 255.0).permute(0, 3, 1, 2).contiguous(), y


def worker_init(worker_id: int):
    """Different numpy RNG stream per DataLoader worker (torch seeds python/torch, not numpy)."""
    s = torch.initial_seed() % 2**32
    np.random.seed((s + worker_id) % 2**32)
