"""Tile statistics of a 600-slide sample (seed 42, 50 per center x ISUP) for notebook 23. Mode 0, TIFF level 1 only.

For each slide: rebuild the Model 2 mosaic from the level 1 image with aug_mask_viz.tile_indices and compare it with
data/cache/tiles_m2_mode0.npy (max pixel difference), cut the level 1 mask at the same tiles, and compute per-tile
background / benign / cancer fractions, cancer tile counts and the random 16-tile erase simulation (1,000 draws,
seed fixed per slide from the image id).

Outputs (outputs/aug_mask_viz/, refuses to overwrite):
  --n 600 (default) : slide_stats.csv, tile_stats.csv (600 x 64 rows), sample.csv
  --n 20            : slide_stats_n20.csv, tile_stats_n20.csv (first 20 slides of the same shuffled sample)
  --n 20 --tag rerun: slide_stats_n20_rerun.csv, tile_stats_n20_rerun.csv
  every run         : one line appended to run_times.csv
Usage: uv run python scripts/aug_mask_viz_stats.py [--n 600] [--tag rerun] [--workers 16]
"""

import argparse
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from panda_repro import aug_mask_viz as av
from panda_repro.tiles_m2 import open_cache

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/aug_mask_viz"
_cache = None


def _init():
    global _cache
    _cache = open_cache(ROOT / "data/cache", 0)


def _one(job):
    image_id, provider, isup, row = job
    try:
        s, t = av.slide_stats(ROOT, image_id, provider, int(isup), _cache[row])
        return {**s, "error": ""}, t
    except Exception:
        return {"image_id": image_id, "provider": provider, "isup": isup,
                "error": traceback.format_exc(limit=1).strip().splitlines()[-1]}, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--tag", default="")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    suffix = ("" if args.n == 600 else f"_n{args.n}") + (f"_{args.tag}" if args.tag else "")
    outs = [OUT / f"slide_stats{suffix}.csv", OUT / f"tile_stats{suffix}.csv"]
    if any(p.exists() for p in outs):
        raise SystemExit(f"refusing to overwrite {[str(p.relative_to(ROOT)) for p in outs if p.exists()]}")
    index = pd.read_csv(ROOT / "data/cache/index.csv")
    sample = av.draw_sample(index)
    if args.n == 600 and not args.tag:
        OUT.mkdir(parents=True, exist_ok=True)
        if (OUT / "sample.csv").exists():
            raise SystemExit("refusing to overwrite sample.csv")
        sample.to_csv(OUT / "sample.csv", index=False)
    s = sample.head(args.n)
    jobs = list(zip(s.image_id, s.provider, s.isup, s.row))
    t0 = time.time()
    with Pool(args.workers, initializer=_init) as pool:
        res = pool.map(_one, jobs, chunksize=1)
    sec = time.time() - t0
    slides = pd.DataFrame([r for r, _ in res])
    tiles = pd.concat([t for _, t in res if t is not None], ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    slides.to_csv(outs[0], index=False)
    tiles.to_csv(outs[1], index=False)
    fail = int((slides.error != "").sum())
    diff = int(slides.max_pixel_diff.max()) if "max_pixel_diff" in slides else -1
    n_diff = int((slides.max_pixel_diff != 0).sum()) if "max_pixel_diff" in slides else -1
    mism = int((slides.get("mask_status") == "shape_mismatch").sum())
    log = OUT / "run_times.csv"
    pd.DataFrame([{"run": f"n{args.n}{('_' + args.tag) if args.tag else ''}", "n": len(slides), "failures": fail,
                   "seconds": round(sec, 1), "workers": args.workers, "max_pixel_diff": diff, "n_pixel_diff_slides": n_diff,
                   "n_shape_mismatch": mism}]).to_csv(log, mode="a", header=not log.exists(), index=False)
    print(f"n={len(slides)} failures={fail} seconds={sec:.1f} max_pixel_diff={diff} slides_with_diff={n_diff} shape_mismatch={mism}")
    print(slides.mask_status.value_counts().to_string())


if __name__ == "__main__":
    main()
