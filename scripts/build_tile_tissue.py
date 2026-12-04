"""Per-tile tissue flags of the 64 Model 2 mosaic tiles, aligned with the Model 2 cache (dataset_m2drop).

Slides with a usable mask: notebook 23 rule (at least one benign or cancer pixel in the level 1 unified mask, i.e.
tissue fraction > 0; dataset_m2drop.slide_mask_tissue). Slides without one (missing / empty / shape mismatch): image
rule on the cached mosaic of the same mode (raw RGB tile mean < 240; dataset_m2drop.image_tissue_tiles).

Full run : data/cache/tile_tissue_mode0.npy, data/cache/tile_tissue_mode2.npy (N x 64 uint8, 1 tissue, 0 background;
           same row order as data/cache/index.csv) and data/cache/tile_tissue_status.csv (row, image_id, status, source).
--n 600  : the notebook 23 sample -> outputs/tile_cancer/tissue_check600_mode{0,2}.npy and tissue_check600_status.csv;
           also recomputes the cancer flags with the refactored dataset_m2drop.slide_tile_cancer ->
           outputs/tile_cancer/recheck600_cancer_mode{0,2}.npy (compared with check600 by scripts/check_tile_tissue.py).
TIFF level 1 only. Refuses to overwrite. Every run appends a line to outputs/tile_cancer/run_times.csv.
Usage: uv run python scripts/build_tile_tissue.py [--n 600] [--workers 16]
"""

import argparse
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from panda_repro import dataset_m2drop as dd
from panda_repro.dataset_m2 import open_cache
from panda_repro.tiles_m2 import N_TILES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/tile_cancer"
MODES = (0, 2)


def _one(job):
    k, image_id, provider, recheck = job
    try:
        status, rows = dd.slide_mask_tissue(ROOT, image_id, provider, MODES)
        cancer = dd.slide_tile_cancer(ROOT, image_id, provider, MODES)[1] if recheck else None
        return k, status, rows, cancer, ""
    except Exception:
        return k, "error", None, None, traceback.format_exc(limit=1).strip().splitlines()[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    cache = ROOT / "data/cache"
    if args.n:
        rows = pd.read_csv(ROOT / "outputs/aug_mask_viz/sample.csv").head(args.n)[["row", "image_id", "provider"]]
        npy = {m: OUT / f"tissue_check{args.n}_mode{m}.npy" for m in MODES}
        recheck = {m: OUT / f"recheck{args.n}_cancer_mode{m}.npy" for m in MODES}
        status_csv, run = OUT / f"tissue_check{args.n}_status.csv", f"tissue_check{args.n}"
    else:
        rows = pd.read_csv(cache / "index.csv")[["row", "image_id", "provider"]]
        assert (rows.row.values == np.arange(len(rows))).all()
        npy = {m: dd.tile_tissue_path(cache, m) for m in MODES}
        recheck = {}
        status_csv, run = cache / "tile_tissue_status.csv", "tissue_full"
    exist = [str(p) for p in list(npy.values()) + list(recheck.values()) + [status_csv] if p.exists()]
    if exist:
        raise SystemExit(f"refusing to overwrite {exist}")
    OUT.mkdir(parents=True, exist_ok=True)
    arr = {m: np.zeros((len(rows), N_TILES), np.uint8) for m in MODES}
    rc = {m: np.zeros((len(rows), N_TILES), np.uint8) for m in recheck}
    status, source, err = [""] * len(rows), [""] * len(rows), [""] * len(rows)
    jobs = [(k, r.image_id, r.provider, bool(recheck)) for k, r in enumerate(rows.itertuples())]
    t0 = time.time()
    with Pool(args.workers) as pool:
        for k, st, res, cancer, e in pool.imap_unordered(_one, jobs, chunksize=4):
            status[k], err[k] = st, e
            if res is not None:
                source[k] = "mask"
                for m in MODES:
                    arr[m][k] = res[m]
            if cancer is not None:
                for m in recheck:
                    rc[m][k] = cancer[m]
    no_mask = [k for k in range(len(rows)) if source[k] == "" and status[k] != "error"]
    for m in MODES:                                  # image rule for slides without a usable mask, every mode
        mm = open_cache(cache, m)
        for k in no_mask:
            arr[m][k] = dd.image_tissue_tiles(np.asarray(mm[int(rows.row.iloc[k])])).astype(np.uint8)
    for k in no_mask:
        source[k] = "image"
    sec = time.time() - t0
    for m in MODES:
        np.save(npy[m], arr[m])
    for m, p in recheck.items():
        np.save(p, rc[m])
    rows.assign(status=status, source=source, error=err).to_csv(status_csv, index=False)
    s = pd.Series(status)
    log = OUT / "run_times.csv"
    pd.DataFrame([{"run": run, "n": len(rows), "failures": int((s == "error").sum()), "seconds": round(sec, 1),
                   "workers": args.workers, **{f"n_{k}": int((s == k).sum()) for k in ("ok", "missing", "empty", "shape_mismatch", "error")}}]).to_csv(
        log, mode="a", header=not log.exists(), index=False)
    print(f"{run}: {len(rows)} slides, {sec:.1f} s, status {s.value_counts().to_dict()}, source {pd.Series(source).value_counts().to_dict()}")


if __name__ == "__main__":
    main()
