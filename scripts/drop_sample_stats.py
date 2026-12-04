"""Simulated tile dropout (dataset_m2drop.choose_drop, v2: tissue tiles only) on the notebook 23 600-slide sample, mode 0,
1000 draws per slide and kind (seed 42). Background tiles: notebook 23 mask rule (no benign / cancer pixel), image rule
(raw tile mean >= 240) for the 6 slides without a mask; the image rule on all slides is reported for reference.

Outputs (refuse to overwrite): outputs/tile_cancer/drop_sample_stats.csv (slide x kind), drop_sample_summary.csv
Usage: uv run python scripts/drop_sample_stats.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from panda_repro import dataset_m2drop as dd
from panda_repro import drop_eval as de
from panda_repro.dataset_m2 import open_cache

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/tile_cancer"


def main():
    files = [OUT / "drop_sample_stats.csv", OUT / "drop_sample_summary.csv"]
    for p in files:
        if p.exists():
            raise SystemExit(f"refusing to overwrite {p}")
    s = pd.read_csv(ROOT / "outputs/aug_mask_viz/sample.csv")
    st = pd.read_csv(OUT / "tissue_check600_status.csv")
    assert (st.image_id.values == s.image_id.values).all()
    cancer = np.load(OUT / "check600_mode0.npy")
    tissue = np.load(OUT / "tissue_check600_mode0.npy")
    t = pd.read_csv(ROOT / "outputs/aug_mask_viz/tile_stats.csv")
    frac = t.assign(tissue=t.benign_frac + t.cancer_frac).pivot(index="image_id", columns="tile", values="tissue").loc[s.image_id]
    cache = open_cache(ROOT / "data/cache", 0)
    bg_img = np.stack([~dd.image_tissue_tiles(np.asarray(cache[int(r)])) for r in s.row])
    has = frac.notna().all(axis=1).values
    bg_mask = bg_img.copy()
    bg_mask[has] = frac.values[has] == 0
    stats = de.sample_stats(s, cancer, tissue, bg_mask, bg_img)
    summ = de.summary(stats)
    stats.to_csv(files[0], index=False)
    summ.to_csv(files[1], index=False)
    print(summ.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
