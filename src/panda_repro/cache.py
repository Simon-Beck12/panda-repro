"""uint8 memmap cache of the 6x6 mosaics (data/tiles/mode{m}/*.png) for fast training reads.

Layout of a cache directory:
  tiles_mode{m}.npy  numpy .npy (open with np.load(..., mmap_mode="r")), shape (N, 1536, 1536, 3),
                     uint8, RGB channel order (the PNG is stored BGR by cv2; we convert on write)
  index.csv          row -> image_id, fold, provider, isup, excluded
  meta.json          shape, dtype, channel order, source, build time
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

SIDE = 1536
SHAPE1 = (SIDE, SIDE, 3)


def read_png_rgb(png: Path) -> np.ndarray:
    img = cv2.imread(str(png), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(png)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def cache_path(cache_dir: Path, mode: int) -> Path:
    return cache_dir / f"tiles_mode{mode}.npy"


def open_cache(cache_dir: Path, mode: int) -> np.ndarray:
    return np.load(cache_path(cache_dir, mode), mmap_mode="r")


def make_index(folds: pd.DataFrame, exclude_ids: set, sample: int | None = None,
               seed: int = 0) -> pd.DataFrame:
    """Row order = folds.csv order (optionally a random sample of it, kept in folds order)."""
    idx = folds[["image_id", "fold", "provider", "isup"]].copy()
    if sample:
        idx = idx.sample(sample, random_state=seed).sort_index()
    idx = idx.reset_index(drop=True)
    idx.insert(0, "row", np.arange(len(idx)))
    idx["excluded"] = idx.image_id.isin(exclude_ids)
    return idx


def _write_chunk(args):
    """Worker: fill rows [lo, hi) of one memmap from PNGs."""
    npy, tiles_dir, ids, lo = args
    mm = np.load(npy, mmap_mode="r+")
    for k, image_id in enumerate(ids):
        mm[lo + k] = read_png_rgb(tiles_dir / f"{image_id}.png")
    mm.flush()
    del mm
    return len(ids)


def build_cache(index: pd.DataFrame, tiles_root: Path, cache_dir: Path, modes=(0, 2),
                workers: int = 16, chunk: int = 32) -> dict:
    """Create tiles_mode{m}.npy for each mode. Refuses to overwrite existing files."""
    from multiprocessing import Pool

    timings = {}
    for m in modes:
        npy = cache_path(cache_dir, m)
        if npy.exists():
            raise FileExistsError(f"refusing to overwrite {npy}")
        mm = np.lib.format.open_memmap(npy, mode="w+", dtype=np.uint8, shape=(len(index),) + SHAPE1)
        del mm
        ids = index.image_id.tolist()
        jobs = [(npy, tiles_root / f"mode{m}", ids[i:i + chunk], i) for i in range(0, len(ids), chunk)]
        t0 = time.perf_counter()
        with Pool(workers) as p:
            n = sum(p.imap_unordered(_write_chunk, jobs))
        timings[m] = {"rows": n, "seconds": round(time.perf_counter() - t0, 2),
                      "bytes": npy.stat().st_size}
    return timings


def verify_cache(index: pd.DataFrame, tiles_root: Path, cache_dir: Path, modes=(0, 2)) -> pd.DataFrame:
    """Per row and mode: number of differing values and max abs diff between PNG (as RGB) and memmap."""
    rows = []
    for m in modes:
        mm = open_cache(cache_dir, m)
        for r in index.itertuples():
            png = read_png_rgb(tiles_root / f"mode{m}" / f"{r.image_id}.png")
            d = np.abs(png.astype(np.int16) - mm[r.row].astype(np.int16))
            rows.append({"mode": m, "row": r.row, "image_id": r.image_id,
                         "n_diff": int((d > 0).sum()), "max_abs_diff": int(d.max())})
    return pd.DataFrame(rows)


# ---- load-speed benchmark -------------------------------------------------------------
def drop_page_cache(path: Path):
    """Ask the kernel to drop cached pages of one file (no root needed for clean pages)."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd) if os.access(path, os.W_OK) else None
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def bench(index: pd.DataFrame, tiles_root: Path, cache_dir: Path, mode: int = 0,
          state: str = "warm", repeats: int = 3, seed: int = 0) -> list[dict]:
    """Time reading every row once in random order into a contiguous RGB array.

    state="cold": page cache of the PNGs / the .npy is dropped before each repeat.
    Reported img/s is single-process.
    """
    rng = np.random.default_rng(seed)
    pngs = [tiles_root / f"mode{mode}" / f"{i}.png" for i in index.image_id]
    npy = cache_path(cache_dir, mode)
    out = []
    for rep in range(repeats):
        order = rng.permutation(len(index))
        for src in ("png", "memmap"):
            if state == "cold":
                for p in (pngs if src == "png" else [npy]):
                    drop_page_cache(p)
            mm = open_cache(cache_dir, mode) if src == "memmap" else None
            t0 = time.perf_counter()
            chk = 0
            for k in order:
                a = read_png_rgb(pngs[k]) if src == "png" else np.array(mm[int(index.row[k])])
                chk += int(a[0, 0, 0])
            dt = time.perf_counter() - t0
            out.append({"mode": mode, "state": state, "repeat": rep, "source": src, "n": len(index),
                        "seconds": round(dt, 3), "img_per_s": round(len(index) / dt, 1)})
    return out


def _read_one(args):
    src, path, row = args
    a = read_png_rgb(path) if src == "png" else np.array(np.load(path, mmap_mode="r")[row])
    return int(a[0, 0, 0])


def bench_parallel(index: pd.DataFrame, tiles_root: Path, cache_dir: Path, mode: int = 0,
                   workers: int = 8, state: str = "warm", repeats: int = 3, seed: int = 0) -> list[dict]:
    """Like `bench`, but rows are read by a process pool (as DataLoader workers would)."""
    from multiprocessing import Pool

    rng = np.random.default_rng(seed)
    pngs = [tiles_root / f"mode{mode}" / f"{i}.png" for i in index.image_id]
    npy = cache_path(cache_dir, mode)
    out = []
    with Pool(workers) as pool:
        for rep in range(repeats):
            order = rng.permutation(len(index))
            for src in ("png", "memmap"):
                if state == "cold":
                    for p in (pngs if src == "png" else [npy]):
                        drop_page_cache(p)
                jobs = [(src, pngs[k] if src == "png" else npy, int(index.row[k])) for k in order]
                t0 = time.perf_counter()
                sum(pool.imap_unordered(_read_one, jobs, chunksize=2))
                dt = time.perf_counter() - t0
                out.append({"mode": mode, "state": state, "repeat": rep, "source": src, "n": len(index),
                            "workers": workers, "seconds": round(dt, 3), "img_per_s": round(len(index) / dt, 1)})
    return out
