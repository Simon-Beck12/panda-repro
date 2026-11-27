"""Make 6x6 tile mosaics (Model 1 rule of the PANDA 1st place solution).

Rule (see docs/original_summary.md):
- read TIFF level 1 (RGB)
- pad with white (255) to a multiple of the tile size, plus tile*mode//2 extra
  (split evenly on both sides) -> mode 0: no shift, mode 2: half-tile shift
- cut into a grid, keep the n tiles with the lowest pixel sum (most tissue),
  pad with white tiles if the grid has fewer than n cells
- place them row-major into a sqrt(n) x sqrt(n) mosaic, saved as lossless PNG
  (raw colors, no inversion; preprocessing belongs to the training code)

Usage:
  uv run python scripts/make_tiles.py --sample 100 --out data/tiles_test --workers 16
  uv run python scripts/make_tiles.py --out data/tiles --workers 16          # all slides
"""

import argparse
import math
import os
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tifffile

ROOT = Path(__file__).resolve().parents[1]


def read_level(path: Path, level: int) -> np.ndarray:
    with tifffile.TiffFile(path) as tif:
        return tif.pages[level].asarray()


BLANK_MEAN = 240  # a tile whose mean pixel value is >= this counts as blank


def select_tiles(img: np.ndarray, tile: int, n_tiles: int, mode: int):
    """Return (tiles[n, tile, tile, 3], n_info, n_info240).

    n_info    = grid cells that are not pure white (any pixel < 255)
    n_info240 = grid cells whose mean pixel value is < BLANK_MEAN
    A slide is "short" under a criterion when that count is < n_tiles.
    """
    h, w, _ = img.shape
    extra = (tile * mode) // 2
    pad_h = (tile - h % tile) % tile + extra
    pad_w = (tile - w % tile) % tile + extra
    padded = np.pad(
        img,
        ((pad_h // 2, pad_h - pad_h // 2), (pad_w // 2, pad_w - pad_w // 2), (0, 0)),
        constant_values=255,
    )
    gh, gw = padded.shape[0] // tile, padded.shape[1] // tile
    grid = padded.reshape(gh, tile, gw, tile, 3).swapaxes(1, 2).reshape(-1, tile, tile, 3)

    sums = grid.reshape(len(grid), -1).sum(axis=1, dtype=np.int64)
    n_info = int((sums < tile * tile * 3 * 255).sum())
    n_info240 = int((sums < tile * tile * 3 * BLANK_MEAN).sum())

    order = np.argsort(sums, kind="stable")[:n_tiles]
    tiles = grid[order]
    if len(tiles) < n_tiles:
        white = np.full((n_tiles - len(tiles), tile, tile, 3), 255, dtype=img.dtype)
        tiles = np.concatenate([tiles, white], axis=0)
    return tiles, n_info, n_info240


def mosaic(tiles: np.ndarray) -> np.ndarray:
    n, t = len(tiles), tiles.shape[1]
    side = math.isqrt(n)
    assert side * side == n, "n_tiles must be a perfect square"
    return tiles.reshape(side, side, t, t, 3).swapaxes(1, 2).reshape(side * t, side * t, 3)


def process(job):
    image_id, cfg = job
    t0 = time.perf_counter()
    rec = {"image_id": image_id}
    try:
        img = read_level(cfg["img_dir"] / f"{image_id}.tiff", cfg["level"])
        rec["level_h"], rec["level_w"] = img.shape[:2]
        for mode in cfg["modes"]:
            out = cfg["out_dir"] / f"mode{mode}" / f"{image_id}.png"
            if out.exists():
                raise FileExistsError(f"refusing to overwrite {out}")
            tiles, n_info, n_info240 = select_tiles(img, cfg["tile"], cfg["n_tiles"], mode)
            m = mosaic(tiles)
            if not cv2.imwrite(str(out), cv2.cvtColor(m, cv2.COLOR_RGB2BGR)):
                raise IOError(f"cv2.imwrite failed: {out}")
            rec[f"n_info_mode{mode}"] = n_info
            rec[f"n_info240_mode{mode}"] = n_info240
        rec["error"] = ""
    except Exception as e:  # recorded, reported at the end
        rec["error"] = f"{type(e).__name__}: {e}"
    rec["seconds"] = round(time.perf_counter() - t0, 3)
    return rec


def stratified_sample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Spread n slides evenly over data_provider x isup_grade cells."""
    rng = np.random.default_rng(seed)
    groups = [g for _, g in df.groupby(["data_provider", "isup_grade"])]
    base, rest = divmod(n, len(groups))
    bonus = set(rng.choice(len(groups), size=rest, replace=False).tolist())
    picks = []
    for i, g in enumerate(groups):
        k = base + (1 if i in bonus else 0)
        picks.append(g.sample(n=k, random_state=int(rng.integers(1 << 31))))
    return pd.concat(picks).sort_values("image_id").reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--sample", type=int, default=0, help="0 = all slides")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--n-tiles", type=int, default=36)
    ap.add_argument("--modes", type=int, nargs="+", default=[0, 2])
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    ap.add_argument("--max-fail", type=int, default=-1,
                    help="abort when failures exceed this (-1 = never abort)")
    ap.add_argument("--progress-every", type=int, default=500)
    args = ap.parse_args()

    data = Path(args.data)
    out_dir = Path(args.out)
    df = pd.read_csv(data / "train.csv")
    if args.sample:
        df = stratified_sample(df, args.sample, args.seed)

    for mode in args.modes:
        (out_dir / f"mode{mode}").mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.csv"
    if manifest_path.exists():
        raise SystemExit(f"refusing to overwrite {manifest_path}")

    cfg = dict(img_dir=data / "train_images", out_dir=out_dir, level=args.level,
               tile=args.tile, n_tiles=args.n_tiles, modes=args.modes)
    jobs = [(i, cfg) for i in df.image_id]

    t0 = time.perf_counter()
    recs, n_fail, aborted = [], 0, False
    with Pool(args.workers) as pool:
        for rec in pool.imap_unordered(process, jobs, chunksize=1):
            recs.append(rec)
            if rec["error"]:
                n_fail += 1
                print(f"FAIL {rec['image_id']}: {rec['error']}", flush=True)
            if len(recs) % args.progress_every == 0:
                el = time.perf_counter() - t0
                print(f"[{time.strftime('%H:%M:%S')}] {len(recs)}/{len(jobs)} "
                      f"failed={n_fail} elapsed={el:.0f}s", flush=True)
            if 0 <= args.max_fail < n_fail:
                aborted = True
                pool.terminate()
                break
    wall = time.perf_counter() - t0

    res = df.merge(pd.DataFrame(recs), on="image_id", how="inner")
    res["wall_s_total"] = round(wall, 1)
    res["workers"] = args.workers
    res.to_csv(manifest_path, index=False)

    print(f"slides_done={len(res)}/{len(jobs)} failed={n_fail} workers={args.workers} "
          f"wall_s={wall:.1f}")
    print(f"mean_s_per_slide(worker)={res['seconds'].mean():.2f} "
          f"slides_per_s(wall)={len(res) / wall:.2f}")
    ok = res[res["error"] == ""]
    for mode in args.modes:
        for col, name in [(f"n_info_mode{mode}", "255"), (f"n_info240_mode{mode}", "240")]:
            short = ok[ok[col] < args.n_tiles]
            by = short.groupby("data_provider").size().to_dict()
            print(f"mode{mode} short(<{args.n_tiles}, blank>={name}): {len(short)} {by}")
    if aborted:
        print(f"ABORTED: failures {n_fail} > max_fail {args.max_fail}")
        raise SystemExit(2)
    if n_fail:
        print(res.loc[res["error"] != "", ["image_id", "error"]].to_string(index=False))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
