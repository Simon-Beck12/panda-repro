"""Debug 1 + 3 (notebook 26): dropout draws on the notebook 23 600-slide sample (outputs/aug_mask_viz/sample.csv),
mode 0, 1000 draws per slide and kind, the training rule (dataset_m2drop.choose_drop) and tables.

Per draw: every cancer tile erased, a Gleason pattern present in the slide gone (radboud raw mask 3 / 4 / 5), the
highest pattern gone, mask-implied ISUP changed / lower (biopsy rule, drop_debug.isup_from_patterns), share of
cancer tiles among the visible tissue tiles.
Outputs (refuse to overwrite): outputs/model2_drop/debug/label_sim_slides.csv, label_sim_summary.csv
Usage: uv run python scripts/drop_debug_labels.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from panda_repro import dataset_m2drop as dd
from panda_repro import drop_debug as dg

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "model2_drop" / "debug"
N, SEED = 1000, 11


def main():
    files = [OUT / "label_sim_slides.csv", OUT / "label_sim_summary.csv"]
    for p in files:
        if p.exists():
            raise SystemExit(f"refusing to overwrite {p}")
    OUT.mkdir(parents=True, exist_ok=True)
    cache = ROOT / "data" / "cache"
    sample = pd.read_csv(ROOT / "outputs" / "aug_mask_viz" / "sample.csv")
    c0, t0 = np.asarray(dd.open_tile_cancer(cache, 0)), np.asarray(dd.open_tile_tissue(cache, 0))
    rows = []
    for i, s in enumerate(sample.itertuples()):
        px = dg.slide_pattern_pixels(ROOT, s.image_id) if s.provider == "radboud" else None
        if px is not None and (c0[s.row] == dd.NO_MASK).all():
            px = None
        for j, kind in enumerate(dd.KINDS):
            rng = np.random.default_rng(np.random.SeedSequence([SEED, i, j]))
            r = dg.label_sim(kind, c0[s.row], t0[s.row], px, N, rng)
            rows.append({"image_id": s.image_id, "provider": s.provider, "isup": s.isup, "kind": kind,
                         "has_mask": not (c0[s.row] == dd.NO_MASK).all(), "n_tissue": int(t0[s.row].sum()),
                         "n_cancer": int((c0[s.row] == 1).sum()), **r})
        if i % 100 == 0:
            print(i, flush=True)
    st = pd.DataFrame(rows)
    st.to_csv(files[0], index=False)
    sm = dg.label_summary(st[st.has_mask])
    sm.to_csv(files[1], index=False)
    print(sm.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
