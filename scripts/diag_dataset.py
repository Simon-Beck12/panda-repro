"""Note: written for the float32-item Dataset (before uint8 items); kept as the record of that diagnosis.

Diagnose Dataset throughput: is it OpenCV thread contention inside DataLoader workers?

Order matters: OpenCV threading is disabled in the parent first (cv2.setNumThreads(0)) and the
single-process per-step timing runs only AFTER all DataLoader tests, because forking workers after
the parent has used OpenCV's thread pool deadlocked the first version of this script.

Variants (fold 0 train rows, batch 3, train augmentation + mixup):
  default   : each worker resets OpenCV to its default thread count (= what the Dataset did before)
  1 thread  : each worker uses cv2.setNumThreads(1)
for num_workers 4, 8, 12, 16. Then per-step ms/img in one process.

Output: outputs/diag_dataset.csv (refuses to overwrite)
Usage:  timeout 600 uv run python scripts/diag_dataset.py
"""

import cv2

cv2.setNumThreads(0)  # parent: no OpenCV thread pool before forking workers

import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from panda_repro.cache import cache_path, drop_page_cache, open_cache  # noqa: E402
from panda_repro.dataset import (MIXUP_P, MosaicDataset, split_fold, to_model_input,  # noqa: E402
                                 train_transform, worker_init)

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache"


def init_default_threads(worker_id):
    worker_init(worker_id)
    cv2.setNumThreads(-1)  # negative = reset to OpenCV default (all cores)


def init_one_thread(worker_id):
    worker_init(worker_id)
    cv2.setNumThreads(1)


def loader(ds, workers, init, n=600):
    drop_page_cache(cache_path(CACHE, 0))
    dl = DataLoader(ds, batch_size=3, shuffle=True, num_workers=workers, worker_init_fn=init, pin_memory=True)
    it = iter(dl)
    for _ in range(10):
        next(it)
    m, t0 = 0, time.perf_counter()
    while m < n:
        m += len(next(it)[0])
    rate = m / (time.perf_counter() - t0)
    del it, dl
    return round(rate, 1)


def steps(rows, n=40, threads=1):
    cv2.setNumThreads(threads)
    mm, tf = open_cache(CACHE, 0), train_transform()
    t = {"read": 0.0, "bgr_invert": 0.0, "augment": 0.0, "to_float_tensor": 0.0}
    for k in range(n):
        t0 = time.perf_counter(); a = np.asarray(mm[int(rows.row[k])]).copy(); t1 = time.perf_counter()
        b = to_model_input(a); t2 = time.perf_counter()
        c = tf(image=b)["image"]; t3 = time.perf_counter()
        torch.from_numpy(c.astype(np.float32).transpose(2, 0, 1) / 255.0); t4 = time.perf_counter()
        for key, dt in zip(t, (t1 - t0, t2 - t1, t3 - t2, t4 - t3)):
            t[key] += dt
    return [{"test": "1 process step", "variant": f"{k} (cv2 threads={threads})", "workers": 0,
             "ms_per_img": round(v / n * 1000, 1)} for k, v in t.items()]


def main():
    out = ROOT / "outputs" / "diag_dataset.csv"
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    torch.manual_seed(42)
    tr, _ = split_fold(CACHE, 0)
    ds = MosaicDataset(CACHE, tr, transform=train_transform(), mixup_p=MIXUP_P)
    rows = []
    for w in (4, 8, 12, 16):
        for name, init in (("default threads", init_default_threads), ("1 thread", init_one_thread)):
            rows.append({"test": "loader", "variant": name, "workers": w, "img_per_s": loader(ds, w, init)})
            print(rows[-1], flush=True)
    rows += steps(tr, threads=1)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(df.to_string(), flush=True)


if __name__ == "__main__":
    main()
