"""Throughput of the Model 1 training Dataset (memmap + preprocessing + augmentation + mixup).

Runs a DataLoader (batch 3, shuffle, fold 0 train rows) for each num_workers value and reports img/s.
The cache file's page cache is dropped before each setting (cold start).
Output: --out (default outputs/bench_dataset.csv; refuses to overwrite).
outputs/bench_dataset.csv was measured with the earlier float32-item Dataset (commit 0413058);
outputs/bench_dataset_uint8.csv with uint8 items + collate_mix.
Usage:  uv run python scripts/bench_dataset.py --workers 4 8 12 --images 1500
"""

import argparse
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from panda_repro.cache import cache_path, drop_page_cache
from panda_repro.dataset import MIXUP_P, MosaicDataset, collate_mix, split_fold, train_transform, worker_init

ROOT = Path(__file__).resolve().parents[1]


def run(ds, workers, n_images, batch=3, warmup_batches=20):
    dl = DataLoader(ds, batch_size=batch, shuffle=True, num_workers=workers,
                    worker_init_fn=worker_init, pin_memory=True, persistent_workers=False,
                    collate_fn=collate_mix)
    it = iter(dl)
    t_start = time.perf_counter()
    for _ in range(warmup_batches):
        next(it)
    t_first = time.perf_counter() - t_start
    n, t0 = 0, time.perf_counter()
    while n < n_images:
        n += len(next(it)["x1"])
    dt = time.perf_counter() - t0
    del it, dl
    return {"workers": workers, "images": n, "seconds": round(dt, 2), "img_per_s": round(n / dt, 1),
            "startup_s": round(t_first, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--workers", type=int, nargs="+", default=[4, 8, 12])
    ap.add_argument("--images", type=int, default=1500)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--out", default="outputs/bench_dataset.csv")
    args = ap.parse_args()
    out = ROOT / args.out
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    out.parent.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(42)
    cache = ROOT / args.cache
    tr, _ = split_fold(cache, args.fold)
    ds = MosaicDataset(cache, tr, transform=train_transform(), mixup_p=MIXUP_P)
    rows = []
    for w in args.workers:
        drop_page_cache(cache_path(cache, 0))
        r = run(ds, w, args.images)
        print(r, flush=True)
        rows.append(r)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
