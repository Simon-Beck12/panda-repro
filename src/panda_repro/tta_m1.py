"""Model 1 (B0) inference as in the original submission (submitted_notebook.ipynb cells 17-19).

Per slide: mode 0 and mode 2 mosaics (256px x 36, row-major), each with 12 TTA views
(ttach Compose[HorizontalFlip, VerticalFlip, Rotate90(0, 90, 180)], ClassificationTTAWrapper merge 'mean' over
logits), value = sum of sigmoid(mean logits); the two modes are averaged. Input: BGR, 255 - x, / 255 (cell 15).
mode 0 is read from the memmap cache, mode 2 from data/tiles/mode2/*.png (same Model 1 rule, no mode-2 cache).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from panda_repro.cache import open_cache, read_png_rgb
from panda_repro.dataset import to_model_input
from panda_repro.train_m2_lib import predict_tta

THRESH = np.array([0.5, 1.5, 2.5, 3.5, 4.5])  # original MyOptimizedRounder default thresholds


class M1InferDataset(Dataset):
    def __init__(self, root: Path, rows: pd.DataFrame, mode: int):
        self.root, self.rows, self.mode = Path(root), rows.reset_index(drop=True), mode
        self._mm = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, k):
        r = self.rows.iloc[k]
        if self.mode == 0:
            if self._mm is None:
                self._mm = open_cache(self.root / "data" / "cache", 0)
            rgb = np.asarray(self._mm[int(r.row)])
        else:
            rgb = read_png_rgb(self.root / "data" / "tiles" / f"mode{self.mode}" / f"{r.image_id}.png")
        return torch.from_numpy(to_model_input(rgb))


@torch.no_grad()
def predict_mode(model, root, rows, mode, device, batch=4, workers=8) -> np.ndarray:
    dl = DataLoader(M1InferDataset(root, rows, mode), batch_size=batch, shuffle=False, num_workers=workers,
                    pin_memory=True)
    out = []
    for x in dl:
        x = x.to(device, non_blocking=True).float().div_(255.0).permute(0, 3, 1, 2).contiguous()
        out.append(torch.sigmoid(predict_tta(model, x, amp=False)).sum(1).cpu().numpy())
    return np.concatenate(out)


def round_default(v: np.ndarray) -> np.ndarray:
    return (np.asarray(v)[:, None] >= THRESH).sum(1)
