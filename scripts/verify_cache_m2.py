"""Compare N random rows of the Model 2 cache with mosaics rebuilt by the original code path.

Reference: `tiles_m2.reference_mosaic` = original s07 `get_tiles` (white-tile padding, default argsort)
+ dataset.py `concat_imgs` (cv2 hconcat of vconcat columns), computed from the TIFF level 1.
Also checks row count / order against data/cache/index.csv.

Output: data/cache/verify_m2_<n>.csv and .json (refuse to overwrite)
Usage: uv run python scripts/verify_cache_m2.py --n 200 --seed 0
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from panda_repro.tiles_m2 import open_cache, reference_mosaic

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache"


def check(args):
    row, image_id = args
    import tifffile
    with tifffile.TiffFile(ROOT / "data" / "train_images" / f"{image_id}.tiff") as t:
        img = t.pages[1].asarray()
    rec = {"row": row, "image_id": image_id}
    for m in (0, 2):
        cached = np.asarray(open_cache(CACHE, m)[row])
        d = np.abs(cached.astype(np.int16) - reference_mosaic(img, m).astype(np.int16))
        rec[f"n_diff_mode{m}"], rec[f"max_abs_mode{m}"] = int((d > 0).sum()), int(d.max())
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    out_csv, out_json = CACHE / f"verify_m2_{args.n}.csv", CACHE / f"verify_m2_{args.n}.json"
    for p in (out_csv, out_json):
        if p.exists():
            raise SystemExit(f"refusing to overwrite {p}")
    index = pd.read_csv(CACHE / "index.csv")
    shapes = {m: list(open_cache(CACHE, m).shape) for m in (0, 2)}
    pick = index.sample(args.n, random_state=args.seed)
    with Pool(args.workers) as p:
        recs = p.map(check, list(zip(pick.row, pick.image_id)))
    v = pd.DataFrame(recs)
    v.to_csv(out_csv, index=False)
    summary = {"index_rows": len(index), "cache_shapes": shapes,
               "rows_match_index": all(s[0] == len(index) for s in shapes.values()),
               "compared": len(v), "excluded_in_sample": int(pick.excluded.sum()),
               **{f"total_diff_mode{m}": int(v[f"n_diff_mode{m}"].sum()) for m in (0, 2)},
               **{f"max_abs_mode{m}": int(v[f"max_abs_mode{m}"].max()) for m in (0, 2)}}
    out_json.write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
