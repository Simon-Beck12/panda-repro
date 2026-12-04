"""Check the per-tile cancer flags against notebook 23. Refuses to overwrite.

Default: outputs/tile_cancer/check600_mode0.npy against outputs/aug_mask_viz/tile_stats.csv (the notebook 23 600-slide
run, mode 0): flag 1 <=> cancer_frac > 0, slides without a mask (cancer_frac NaN) <=> 255 -> outputs/tile_cancer/check600.json
--full: the same 600 rows of data/cache/tile_cancer_mode{0,2}.npy against check600 (equality) and the status
        -> outputs/tile_cancer/check600_full.json
Usage: uv run python scripts/check_tile_cancer.py [--full]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from panda_repro import dataset_m2drop as dd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/tile_cancer"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()
    out = OUT / ("check600_full.json" if args.full else "check600.json")
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    st = pd.read_csv(OUT / "check600_status.csv")
    chk = {m: np.load(OUT / f"check600_mode{m}.npy") for m in (0, 2)}
    res = {"n": len(st), "status_counts": st.status.value_counts().to_dict()}
    if args.full:
        for m in (0, 2):
            full = dd.open_tile_cancer(ROOT / "data/cache", m)
            res[f"mode{m}_rows_equal"] = int(sum(np.array_equal(full[r], chk[m][k]) for k, r in enumerate(st.row)))
        full_st = pd.read_csv(ROOT / "data/cache/tile_cancer_status.csv").set_index("row")
        res["status_equal"] = bool((full_st.loc[st.row, "status"].values == st.status.values).all())
    else:
        t = pd.read_csv(ROOT / "outputs/aug_mask_viz/tile_stats.csv")
        ref = t.pivot(index="image_id", columns="tile", values="cancer_frac").loc[st.image_id]
        ref = np.where(ref.isna(), dd.NO_MASK, (ref > 0).astype(np.uint8)).astype(np.uint8)
        res["tiles_compared"] = int(ref.size)
        res["tiles_different"] = int((ref != chk[0]).sum())
        res["slides_with_difference"] = int((ref != chk[0]).any(axis=1).sum())
        res["slides_no_mask_nb23"] = int((ref == dd.NO_MASK).all(axis=1).sum())
        res["cancer_tiles_mode0"] = int((chk[0] == 1).sum())
        res["cancer_tiles_mode2"] = int((chk[2] == 1).sum())
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
