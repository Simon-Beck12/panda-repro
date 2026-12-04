"""Check the per-tile tissue flags against notebook 23. Refuses to overwrite.

Default -> outputs/tile_cancer/tissue_check600.json:
  (a) tissue_check600_mode0.npy against outputs/aug_mask_viz/tile_stats.csv (notebook 23 600-slide run, mode 0):
      slides with a mask: flag 1 <=> benign_frac + cancer_frac > 0; slides without: the image rule on the cache
      (and, for slides without a mask, mode 2 against the image rule on the mode 2 cache)
  (b) recheck600_cancer_mode{0,2}.npy (refactored slide_tile_cancer) == check600_mode{0,2}.npy (first build)
  (c) no cancer tile is a background tile (cancer flag 1 -> tissue flag 1), modes 0 and 2
--full -> tissue_check600_full.json: the same 600 rows of data/cache/tile_tissue_mode{0,2}.npy == tissue_check600, status
Usage: uv run python scripts/check_tile_tissue.py [--full]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from panda_repro import dataset_m2drop as dd
from panda_repro.dataset_m2 import open_cache

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/tile_cancer"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()
    out = OUT / ("tissue_check600_full.json" if args.full else "tissue_check600.json")
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    st = pd.read_csv(OUT / "tissue_check600_status.csv")
    chk = {m: np.load(OUT / f"tissue_check600_mode{m}.npy") for m in (0, 2)}
    res = {"n": len(st), "source_counts": st.source.value_counts().to_dict()}
    if args.full:
        for m in (0, 2):
            full = dd.open_tile_tissue(ROOT / "data/cache", m)
            res[f"mode{m}_rows_equal"] = int(sum(np.array_equal(full[r], chk[m][k]) for k, r in enumerate(st.row)))
        fs = pd.read_csv(ROOT / "data/cache/tile_tissue_status.csv").set_index("row").loc[st.row]
        res["status_equal"] = bool((fs.status.values == st.status.values).all() and (fs.source.values == st.source.values).all())
    else:
        t = pd.read_csv(ROOT / "outputs/aug_mask_viz/tile_stats.csv")
        frac = t.assign(tissue=t.benign_frac + t.cancer_frac).pivot(index="image_id", columns="tile", values="tissue").loc[st.image_id]
        has = frac.notna().all(axis=1).values
        ref = np.zeros((len(st), 64), np.uint8)
        ref[has] = (frac.values[has] > 0).astype(np.uint8)
        cache = open_cache(ROOT / "data/cache", 0)
        for k in np.flatnonzero(~has):
            ref[k] = dd.image_tissue_tiles(np.asarray(cache[int(st.row.iloc[k])]))
        cache2 = open_cache(ROOT / "data/cache", 2)
        res["a_mode2_no_mask_tiles_different_from_image_rule"] = int(sum(
            (dd.image_tissue_tiles(np.asarray(cache2[int(st.row.iloc[k])])) != chk[2][k]).sum() for k in np.flatnonzero(~has)))
        res["a_tiles_compared"] = int(ref.size)
        res["a_tiles_different"] = int((ref != chk[0]).sum())
        res["a_slides_mask_rule"], res["a_slides_image_rule"] = int(has.sum()), int((~has).sum())
        res["a_source_matches_mask_presence"] = bool(((st.source == "mask").values == has).all())
        for m in (0, 2):
            first = np.load(OUT / f"check600_mode{m}.npy")
            again = np.load(OUT / f"recheck600_cancer_mode{m}.npy")
            res[f"b_mode{m}_cancer_tiles_different"] = int((first[has] != again[has]).sum())
            res[f"c_mode{m}_cancer_tiles_on_background"] = int(((first == 1) & (chk[m] == 0)).sum())
            res[f"tissue_tiles_mode{m}"] = int(chk[m].sum())
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
