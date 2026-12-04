"""Per-tile cancer flags (1 cancer pixel or more in the level 1 unified mask, aug_mask_viz.cancer_tiles) of the 64
Model 2 mosaic tiles, aligned with the Model 2 cache (dataset_m2drop.slide_tile_cancer).

Full run : data/cache/tile_cancer_mode0.npy, data/cache/tile_cancer_mode2.npy (N x 64 uint8: 1 cancer, 0 no cancer,
           255 no usable mask; same row order as data/cache/index.csv) and data/cache/tile_cancer_status.csv.
--n 600  : the notebook 23 sample (outputs/aug_mask_viz/sample.csv, first n rows) -> outputs/tile_cancer/check600_mode{0,2}.npy
           and check600_status.csv, for scripts/check_tile_cancer.py.
TIFF level 1 only. Refuses to overwrite. Every run appends a line to outputs/tile_cancer/run_times.csv.
Usage: uv run python scripts/build_tile_cancer.py [--n 600] [--workers 16]
"""

import argparse
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from panda_repro import dataset_m2drop as dd
from panda_repro.tiles_m2 import N_TILES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/tile_cancer"
MODES = (0, 2)


def _one(job):
    k, image_id, provider = job
    try:
        status, rows = dd.slide_tile_cancer(ROOT, image_id, provider, MODES)
        return k, status, rows, ""
    except Exception:
        return k, "error", None, traceback.format_exc(limit=1).strip().splitlines()[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    cache = ROOT / "data/cache"
    if args.n:
        rows = pd.read_csv(ROOT / "outputs/aug_mask_viz/sample.csv").head(args.n)[["row", "image_id", "provider"]]
        npy = {m: OUT / f"check{args.n}_mode{m}.npy" for m in MODES}
        status_csv, run = OUT / f"check{args.n}_status.csv", f"check{args.n}"
    else:
        rows = pd.read_csv(cache / "index.csv")[["row", "image_id", "provider"]]
        assert (rows.row.values == np.arange(len(rows))).all()
        npy = {m: dd.tile_cancer_path(cache, m) for m in MODES}
        status_csv, run = cache / "tile_cancer_status.csv", "full"
    exist = [str(p) for p in list(npy.values()) + [status_csv] if p.exists()]
    if exist:
        raise SystemExit(f"refusing to overwrite {exist}")
    OUT.mkdir(parents=True, exist_ok=True)
    arr = {m: np.full((len(rows), N_TILES), dd.NO_MASK, np.uint8) for m in MODES}
    status, err = [""] * len(rows), [""] * len(rows)
    jobs = [(k, r.image_id, r.provider) for k, r in enumerate(rows.itertuples())]
    t0 = time.time()
    with Pool(args.workers) as pool:
        for k, st, res, e in pool.imap_unordered(_one, jobs, chunksize=4):
            status[k], err[k] = st, e
            if res is not None:
                for m in MODES:
                    arr[m][k] = res[m]
    sec = time.time() - t0
    for m in MODES:
        np.save(npy[m], arr[m])
    rows.assign(status=status, error=err).to_csv(status_csv, index=False)
    s = pd.Series(status)
    log = OUT / "run_times.csv"
    pd.DataFrame([{"run": run, "n": len(rows), "failures": int((s == "error").sum()), "seconds": round(sec, 1),
                   "workers": args.workers, **{f"n_{k}": int((s == k).sum()) for k in ("ok", "missing", "empty", "shape_mismatch", "error")}}]).to_csv(
        log, mode="a", header=not log.exists(), index=False)
    print(f"{run}: {len(rows)} slides, {sec:.1f} s, status {s.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
