"""Compare the notebook 23 tissue-tile rule (mask: at least one benign or cancer pixel, i.e. tissue_frac > 0) with an
image rule (raw RGB tile mean < 240, report.BLANK_MEAN) on the notebook 23 600-slide sample, mode 0, slides with a mask.
The image rule is the fallback for slides without a usable mask in the tile dropout (dataset_m2drop).

Output (refuses to overwrite): outputs/tile_cancer/tissue_criterion_check.csv (per provider: tile counts of the 2 x 2 table)
Usage: uv run python scripts/tissue_criterion_check.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from panda_repro import dataset_m2drop as dd
from panda_repro.dataset_m2 import open_cache

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/tile_cancer/tissue_criterion_check.csv"


def main():
    if OUT.exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    s = pd.read_csv(ROOT / "outputs/aug_mask_viz/sample.csv")
    t = pd.read_csv(ROOT / "outputs/aug_mask_viz/tile_stats.csv").dropna(subset=["cancer_frac"])
    mask_tissue = (t.benign_frac + t.cancer_frac > 0).values.reshape(-1, 64)
    ids = t.image_id.values.reshape(-1, 64)[:, 0]
    rows = s.set_index("image_id").loc[ids]
    cache = open_cache(ROOT / "data/cache", 0)
    img_tissue = np.stack([dd.image_tissue_tiles(np.asarray(cache[int(r)])) for r in rows.row])
    out = []
    for pv in ("radboud", "karolinska"):
        sel = (rows.provider == pv).values
        m, i = mask_tissue[sel], img_tissue[sel]
        out.append({"provider": pv, "slides": int(sel.sum()), "tiles": int(m.size),
                    "mask_tissue_img_tissue": int((m & i).sum()), "mask_tissue_img_bg": int((m & ~i).sum()),
                    "mask_bg_img_tissue": int((~m & i).sum()), "mask_bg_img_bg": int((~m & ~i).sum()),
                    "agreement": float((m == i).mean())})
    pd.DataFrame(out).to_csv(OUT, index=False)
    print(pd.DataFrame(out).to_string(index=False))


if __name__ == "__main__":
    main()
