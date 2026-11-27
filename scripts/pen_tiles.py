"""Count ink tiles among the 36 selected tiles (mode 0) for pen suspects and a control set.

Control: the same number of random non-suspect slides (seed 0), to show the rule's false-positive rate.
Output: data/pen_tiles.csv (refuses to overwrite)
Usage:  uv run python scripts/pen_tiles.py --workers 16
"""

import argparse
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from panda_repro.ink import TILE_FG_MIN, TILE_INK_MIN, slide_ink_summary

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--mode", type=int, default=0)
    args = ap.parse_args()
    out = ROOT / "data" / "pen_tiles.csv"
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")

    pen = pd.read_csv(ROOT / "data" / "pen_suspect.csv")
    feat = pd.read_csv(ROOT / "data" / "slide_features.csv", keep_default_na=False)
    ex = set(pd.read_csv(ROOT / "data" / "exclude.csv").image_id)
    pool_ids = feat[~feat.image_id.isin(pen.image_id) & ~feat.image_id.isin(ex)]
    ctrl = pool_ids.sample(len(pen), random_state=0)
    sets = pd.concat([pen[["image_id"]].assign(set="pen_suspect"),
                      ctrl[["image_id"]].assign(set="control")], ignore_index=True)

    t0 = time.perf_counter()
    fn = partial(slide_ink_summary, tiles_dir=ROOT / "data" / "tiles" / f"mode{args.mode}")
    with Pool(args.workers) as p:
        recs = p.map(fn, sets.image_id, chunksize=8)
    df = sets.merge(pd.DataFrame(recs), on="image_id")
    df = df.merge(feat[["image_id", "data_provider", "isup_grade"]], on="image_id")
    df = df.merge(pen[["image_id", "pen_color", "ink_max"]], on="image_id", how="left")
    df.to_csv(out, index=False)
    print(f"mode={args.mode} tile_ink_min={TILE_INK_MIN} tile_fg_min={TILE_FG_MIN} "
          f"rows={len(df)} wall_s={time.perf_counter() - t0:.1f} -> {out}")
    print(df.groupby("set")[["n_ink", "n_ink_first12", "n_tissue"]].describe().T.round(2).to_string())


if __name__ == "__main__":
    main()
