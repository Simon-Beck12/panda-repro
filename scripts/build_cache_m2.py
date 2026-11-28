"""Build the Model 2 (B1) mosaic cache straight from the TIFFs (level 1, 192px x 64, column-major).

Rows follow data/cache/index.csv (same order as the Model 1 cache). Writes, refusing to overwrite:
  data/cache/tiles_m2_mode{0,2}.npy   (N, 1536, 1536, 3) uint8 RGB
  data/cache/meta_m2.json             shape, rule, timings, tissue-tile counts summary
  data/cache/tissue_m2.csv            row, image_id, n_info / n_info240 per mode

Usage: uv run python scripts/build_cache_m2.py --workers 16
"""

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from panda_repro.tiles_m2 import N_TILES, SIDE, TILE, build_mosaic, cache_path, make_tiles_module

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache"
IMG_DIR = ROOT / "data" / "train_images"


def work(args):
    """Fill rows [lo, lo+len(ids)) of both mode memmaps; return per-row tissue counts."""
    ids, lo, modes = args
    mt = make_tiles_module()
    mms = {m: np.load(cache_path(CACHE, m), mmap_mode="r+") for m in modes}
    recs = []
    for k, image_id in enumerate(ids):
        img = mt.read_level(IMG_DIR / f"{image_id}.tiff", 1)
        rec = {"row": lo + k, "image_id": image_id}
        for m in modes:
            mos, n_info, n240 = build_mosaic(img, m)
            mms[m][lo + k] = mos
            rec[f"n_info_mode{m}"], rec[f"n_info240_mode{m}"] = n_info, n240
        recs.append(rec)
    for mm in mms.values():
        mm.flush()
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--modes", type=int, nargs="+", default=[0, 2])
    args = ap.parse_args()
    outs = [cache_path(CACHE, m) for m in args.modes] + [CACHE / "meta_m2.json", CACHE / "tissue_m2.csv"]
    for p in outs:
        if p.exists():
            raise SystemExit(f"refusing to overwrite {p}")

    index = pd.read_csv(CACHE / "index.csv")
    assert (index.row.values == np.arange(len(index))).all()
    for m in args.modes:
        mm = np.lib.format.open_memmap(cache_path(CACHE, m), mode="w+", dtype=np.uint8,
                                       shape=(len(index), SIDE, SIDE, 3))
        del mm
    ids = index.image_id.tolist()
    jobs = [(ids[i:i + args.chunk], i, args.modes) for i in range(0, len(ids), args.chunk)]
    t0 = time.perf_counter()
    recs, done = [], 0
    with Pool(args.workers) as pool:
        for r in pool.imap_unordered(work, jobs):
            recs += r
            done += len(r)
            if done % 1024 < args.chunk:
                print(f"{done}/{len(ids)} {time.perf_counter() - t0:.0f}s", flush=True)
    wall = time.perf_counter() - t0
    tissue = pd.DataFrame(recs).sort_values("row").reset_index(drop=True)
    assert (tissue.image_id.values == index.image_id.values).all()
    tissue.to_csv(CACHE / "tissue_m2.csv", index=False)
    meta = {"shape": [len(index), SIDE, SIDE, 3], "dtype": "uint8", "channels": "RGB",
            "rule": f"TIFF level 1, {TILE}px x {N_TILES} tiles, lowest pixel sum first, white padding, "
                    "mode 2 = half-tile (96px) shift, column-major 8x8 (tile k at row k%8, col k//8)",
            "row_order": "data/cache/index.csv (same as tiles_mode0.npy)",
            "files": {str(m): cache_path(CACHE, m).name for m in args.modes},
            "bytes_per_mode": cache_path(CACHE, args.modes[0]).stat().st_size,
            "wall_s": round(wall, 1), "workers": args.workers,
            "short_255": {str(m): int((tissue[f"n_info_mode{m}"] < N_TILES).sum()) for m in args.modes},
            "short_240": {str(m): int((tissue[f"n_info240_mode{m}"] < N_TILES).sum()) for m in args.modes}}
    (CACHE / "meta_m2.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print(json.dumps(meta, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
