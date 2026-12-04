"""48 x 48 unified mask maps (0 background, 1 benign, 2 cancer, 255 no usable mask) aligned with the Model 2 cache.

Full run : data/cache/mask48_mode0.npy, data/cache/mask48_mode2.npy (N x 48 x 48 uint8, same row order as
           data/cache/index.csv / tiles_m2_mode{0,2}.npy) and data/cache/mask48_status.csv (row, image_id, status).
--n 20   : the first 20 slides of outputs/aug_mask_viz/sample.csv (the notebook 23 20-slide run) ->
           outputs/mask48/check20_mode{0,2}.npy and check20_status.csv, for scripts/check_mask48.py.
TIFF level 1 only. Refuses to overwrite. Every run appends a line to outputs/mask48/run_times.csv.
Usage: uv run python scripts/build_mask48.py [--n 20] [--workers 16]
"""

import argparse
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from panda_repro import dataset_m2seg as ds

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/mask48"
MODES = (0, 2)


def _one(job):
    k, image_id, provider = job
    try:
        status, maps = ds.slide_mask48(ROOT, image_id, provider, MODES)
        return k, status, maps, ""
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
        npy = {m: ds.mask48_path(cache, m) for m in MODES}
        status_csv, run = cache / "mask48_status.csv", "full"
    exist = [str(p) for p in list(npy.values()) + [status_csv] if p.exists()]
    if exist:
        raise SystemExit(f"refusing to overwrite {exist}")
    OUT.mkdir(parents=True, exist_ok=True)
    arr = {m: np.lib.format.open_memmap(npy[m].with_suffix(".tmp.npy"), mode="w+", dtype=np.uint8, shape=(len(rows), ds.SEG, ds.SEG))
           for m in MODES}
    status, err = [""] * len(rows), [""] * len(rows)
    jobs = [(k, r.image_id, r.provider) for k, r in enumerate(rows.itertuples())]
    t0 = time.time()
    with Pool(args.workers) as pool:
        for k, st, maps, e in pool.imap_unordered(_one, jobs, chunksize=4):
            status[k], err[k] = st, e
            for m in MODES:
                arr[m][k] = maps[m] if maps is not None else ds.IGNORE
    sec = time.time() - t0
    for m in MODES:
        arr[m].flush()
        del arr[m]
        npy[m].with_suffix(".tmp.npy").rename(npy[m])
    rows.assign(status=status, error=err).to_csv(status_csv, index=False)
    s = pd.Series(status)
    log = OUT / "run_times.csv"
    pd.DataFrame([{"run": run, "n": len(rows), "failures": int((s == "error").sum()), "seconds": round(sec, 1),
                   "workers": args.workers, **{f"n_{k}": int((s == k).sum()) for k in ("ok", "missing", "empty", "shape_mismatch", "error")}}]).to_csv(
        log, mode="a", header=not log.exists(), index=False)
    print(f"{run}: {len(rows)} slides, {sec:.1f} s, status {s.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
