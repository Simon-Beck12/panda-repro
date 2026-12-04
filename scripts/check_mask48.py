"""Check the 48 x 48 mask maps against notebook 23 (outputs/aug_mask_viz/). Refuses to overwrite.

Default: outputs/mask48/check20_mode{0,2}.npy against
  (a) the notebook 23 path: aug_mask_viz.slide_mosaics(...)["mask"] -> downsample_mask (mode 0), cell by cell
  (b) outputs/aug_mask_viz/tile_stats_n20.csv (mode 0): a tile with no cancer / benign / tissue pixel must have no
      cancer / benign / tissue cell (exact implications of the majority rule; cell counts are not compared)
  -> outputs/mask48/check20.json
--full: the same 20 rows of data/cache/mask48_mode{0,2}.npy against check20 (byte equality) -> outputs/mask48/check20_full.json
Usage: uv run python scripts/check_mask48.py [--full]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from panda_repro import aug_mask_viz as av
from panda_repro import dataset_m2seg as ds

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/mask48"


def tile_cells(m48: np.ndarray, k: int) -> np.ndarray:
    """6 x 6 cells of mosaic tile k (column-major: row k % 8, column k // 8)."""
    r, c, n = k % 8, k // 8, ds.SEG // 8
    return m48[r * n:(r + 1) * n, c * n:(c + 1) * n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()
    out = OUT / ("check20_full.json" if args.full else "check20.json")
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    st = pd.read_csv(OUT / "check20_status.csv")
    chk = {m: np.load(OUT / f"check20_mode{m}.npy") for m in (0, 2)}
    res = {"n": len(st)}
    if args.full:
        for m in (0, 2):
            full = ds.open_mask48(ROOT / "data/cache", m)
            res[f"mode{m}_rows_equal"] = int(sum(np.array_equal(full[r], chk[m][k]) for k, r in enumerate(st.row)))
        res["status_equal"] = bool((pd.read_csv(ROOT / "data/cache/mask48_status.csv").set_index("row").loc[st.row, "status"].values
                                    == st.status.values).all())
    else:
        diff = []
        for k, r in enumerate(st.itertuples()):
            s = av.slide_mosaics(ROOT, r.image_id, r.provider, 0)
            ref = av.downsample_mask(s["mask"], ds.SEG) if s["status"] == "ok" else np.full((ds.SEG, ds.SEG), ds.IGNORE, np.uint8)
            diff.append(int((ref != chk[0][k]).sum()))
        res["a_mode0_cells_different_from_nb23_path"] = int(sum(diff))
        res["a_slides_with_difference"] = int(sum(d > 0 for d in diff))
        t = pd.read_csv(ROOT / "outputs/aug_mask_viz/tile_stats_n20.csv")
        viol = {"cancer_cell_without_cancer_pixel": 0, "benign_cell_without_benign_pixel": 0, "tissue_cell_without_tissue_pixel": 0}
        n_tiles = 0
        for k, r in enumerate(st.itertuples()):
            tt = t[t.image_id == r.image_id].set_index("tile")
            for j in range(64):
                c, f = tile_cells(chk[0][k], j), tt.loc[j]
                n_tiles += 1
                viol["cancer_cell_without_cancer_pixel"] += int(f.cancer_frac == 0 and (c == 2).any())
                viol["benign_cell_without_benign_pixel"] += int(f.benign_frac == 0 and (c == 1).any())
                viol["tissue_cell_without_tissue_pixel"] += int(f.bg_frac == 1 and (c > 0).any())
        res["b_tiles_checked"] = n_tiles
        res.update({f"b_{k}": v for k, v in viol.items()})
        res["mode2_cells_per_class"] = {int(v): int((chk[2] == v).sum()) for v in np.unique(chk[2])}
        res["mode0_cells_per_class"] = {int(v): int((chk[0] == v).sum()) for v in np.unique(chk[0])}
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
