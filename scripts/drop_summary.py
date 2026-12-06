"""Score the tile dropout OOFs against final_2 on the same slides (panda_repro.drop_compare).

Inputs: outputs/model2_final2/final2_oof.csv (F2), outputs/model2_drop/drop_random_oof.csv (A, folds 0-4),
outputs/model2_drop/drop_cancer_free_oof_fold0-3.csv (B, folds 0-3; fold 4 postponed).
Outputs (refuse to overwrite), all in outputs/model2_drop/compare/:
  oof_compare_fold0-3.csv, oof_compare_fold0-4.csv  per slide raw_* / pred_* and kept
  qwk_table.csv    QWK with 95% paired slide-bootstrap intervals, scope x slide set x provider x model
  diff_table.csv   paired differences (fold 0-3: A-F2, B-F2, B-A; fold 0-4: A-F2) with 95% intervals
  qwk_per_fold.csv QWK per fold and provider (folds 0-4; B empty for fold 4)
  change_table.csv slides whose grade changed (fold 0-3)
  curves.csv       per-epoch log.csv of folds 0-3, F2, A, B
  examples.npz     dropout example draws on 4 slides (mode 0) for the notebook figure
Usage: uv run python scripts/drop_summary.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from panda_repro import dataset_m2drop as dd
from panda_repro import drop_compare as dc
from panda_repro.dataset_m2 import load_rows

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "model2_drop" / "compare"


def main():
    names = ("oof_compare_fold0-3", "oof_compare_fold0-4", "qwk_table", "diff_table", "qwk_per_fold", "change_table", "curves")
    files = {k: OUT / f"{k}.csv" for k in names}
    for p in [*files.values(), OUT / "examples.npz"]:
        if p.exists():
            raise SystemExit(f"refusing to overwrite {p}")
    OUT.mkdir(parents=True, exist_ok=True)
    read = lambda p: pd.read_csv(ROOT / "outputs" / p)
    removed = set(read("model2/noise_removed_final2_rad13_08_ka15_10.csv").image_id)
    oofs = {"F2": read("model2_final2/final2_oof.csv"), "A": read("model2_drop/drop_random_oof.csv"),
            "B": read("model2_drop/drop_cancer_free_oof_fold0-3.csv")}
    scores, diffs, ms = [], [], {}
    for scope, (folds, keys, pairs) in dc.SCOPES.items():
        m = dc.build({k: oofs[k] for k in keys}, removed, folds)
        ms[scope] = m
        s, d = dc.tables(m, scope, keys, pairs)
        scores.append(s)
        diffs.append(d)
    f5 = dc.fold_table(ms["fold 0-4"], ("F2", "A"))
    f4 = dc.fold_table(ms["fold 0-3"], ("B",))
    folds = f5.merge(f4.drop(columns="n"), on=["fold", "provider"], how="left")
    runs = {"F2": "outputs/model2_final2/final2_fold{f}_seed1222_ep30",
            "A": "outputs/model2_drop/drop_random_fold{f}_seed1222_ep30",
            "B": "outputs/model2_drop/drop_cancer_free_fold{f}_seed1222_ep30"}
    tables = {"oof_compare_fold0-3": ms["fold 0-3"], "oof_compare_fold0-4": ms["fold 0-4"],
              "qwk_table": pd.concat(scores, ignore_index=True), "diff_table": pd.concat(diffs, ignore_index=True),
              "qwk_per_fold": folds, "change_table": dc.change_table(ms["fold 0-3"], dc.PAIRS),
              "curves": dc.curves(runs, ROOT, (0, 1, 2, 3))}
    for k, t in tables.items():
        t.to_csv(files[k], index=False)
        if k in ("diff_table", "qwk_per_fold", "change_table"):
            print(f"== {k}\n{t.round(4).to_string(index=False)}")

    cache = ROOT / "data" / "cache"
    rows = load_rows(cache, ROOT / "data" / "train.csv")
    status = pd.read_csv(cache / "tile_cancer_status.csv").set_index("row").status
    c0, t0 = np.asarray(dd.open_tile_cancer(cache, 0)), np.asarray(dd.open_tile_tissue(cache, 0))
    picks = dc.pick_examples(rows, status, c0)
    ex = dc.make_examples(np.load(cache / "tiles_m2_mode0.npy", mmap_mode="r"), c0, t0, rows, picks)
    np.savez_compressed(OUT / "examples.npz", **ex)
    print("examples:", list(zip(ex["image_id"], ex["provider"], ex["isup"])))


if __name__ == "__main__":
    main()
