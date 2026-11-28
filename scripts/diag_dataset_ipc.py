"""Note: written for the float32-item Dataset (before uint8 items); kept as the record of that diagnosis.

Second diagnosis: is the main process (worker -> main transfer of float32 tensors) the bottleneck?

Variants with 8 workers (fold 0 train rows, batch 3):
  float32 + pin_memory     : current Dataset output (28 MB per image)
  float32, no pin_memory
  uint8 + pin_memory       : same pipeline but the item is returned as uint8 HWC (7 MB per image);
                             the /255 and transpose would move to the GPU (diagnosis only, Dataset unchanged)
  float32 no augmentation  : read + BGR/invert + float only
Also: single-process items/s of the full __getitem__ (no DataLoader).

Output: outputs/diag_dataset_ipc.csv (refuses to overwrite)
Usage:  timeout 600 uv run python scripts/diag_dataset_ipc.py
"""

import cv2

cv2.setNumThreads(0)

import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from panda_repro.cache import cache_path, drop_page_cache  # noqa: E402
from panda_repro.dataset import MIXUP_P, MosaicDataset, ordinal_label, split_fold, train_transform, worker_init  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache"


class Uint8Item(MosaicDataset):
    """Diagnosis only: same augmentation + mixup, returns uint8 HWC instead of float32 CHW."""

    def __getitem__(self, k):
        img = self._image(k)
        label = ordinal_label(self.rows.isup[k])
        if self.transform is not None and self.mixup_p > 0 and np.random.rand() < self.mixup_p:
            j = np.random.randint(len(self.rows))
            gamma = np.random.beta(1, 1)
            img = (img * gamma + self._image(j) * (1 - gamma)).astype(np.uint8)
            label = label * gamma + ordinal_label(self.rows.isup[j]) * (1 - gamma)
        return torch.from_numpy(np.ascontiguousarray(img)), torch.from_numpy(label.astype(np.float32))


def loader(ds, workers=8, pin=True, n=600):
    drop_page_cache(cache_path(CACHE, 0))
    dl = DataLoader(ds, batch_size=3, shuffle=True, num_workers=workers, worker_init_fn=worker_init, pin_memory=pin)
    it = iter(dl)
    for _ in range(10):
        next(it)
    m, t0 = 0, time.perf_counter()
    while m < n:
        m += len(next(it)[0])
    rate = m / (time.perf_counter() - t0)
    del it, dl
    return round(rate, 1)


def single(ds, n=40):
    t0 = time.perf_counter()
    for k in range(n):
        ds[k]
    return round(n / (time.perf_counter() - t0), 1)


def main():
    out = ROOT / "outputs" / "diag_dataset_ipc.csv"
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    torch.manual_seed(42)
    tr, _ = split_fold(CACHE, 0)
    f32 = MosaicDataset(CACHE, tr, transform=train_transform(), mixup_p=MIXUP_P)
    u8 = Uint8Item(CACHE, tr, transform=train_transform(), mixup_p=MIXUP_P)
    noaug = MosaicDataset(CACHE, tr)
    rows = []
    for name, ds, pin in [("float32 + pin_memory", f32, True), ("float32, no pin_memory", f32, False),
                          ("uint8 + pin_memory", u8, True), ("float32, no augmentation", noaug, True)]:
        rows.append({"variant": name, "workers": 8, "img_per_s": loader(ds, pin=pin)})
        print(rows[-1], flush=True)
    for name, ds in [("1 process float32 (full item)", f32), ("1 process uint8 (full item)", u8)]:
        rows.append({"variant": name, "workers": 0, "img_per_s": single(ds)})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main()
