"""Debug 3 + 4 (notebook 26): where final_2 -> A / B lost OOF QWK, on outputs/model2_drop/compare/oof_compare_fold0-3.csv.

Groups: ISUP, tissue tiles (mode 0), cancer share among tissue tiles (mode 0, mask slides), mask yes / no, fold.
Per provider x group: accuracy, mean raw bias, QWK and paired bootstrap A-F2, B-F2 (1000, seed 0) where >= 2 label
classes and >= 30 slides. Confusion matrices of F2, A, B per provider.
Outputs (refuse to overwrite): outputs/model2_drop/debug/error_by_group.csv, confusion.csv, oof_features.csv
Usage: uv run python scripts/drop_debug_errors.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from panda_repro import dataset_m2drop as dd
from panda_repro import drop_debug as dg
from panda_repro.dataset_m2 import load_rows

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "model2_drop" / "debug"


def main():
    files = {k: OUT / f"{k}.csv" for k in ("error_by_group", "confusion", "oof_features")}
    for p in files.values():
        if p.exists():
            raise SystemExit(f"refusing to overwrite {p}")
    cache = ROOT / "data" / "cache"
    m = pd.read_csv(ROOT / "outputs" / "model2_drop" / "compare" / "oof_compare_fold0-3.csv")
    rows = load_rows(cache, ROOT / "data" / "train.csv")
    c0, t0 = np.asarray(dd.open_tile_cancer(cache, 0)), np.asarray(dd.open_tile_tissue(cache, 0))
    f = dg.slide_features(m, rows, c0, t0)
    f["fold_s"] = f.fold.astype(str)
    g = pd.concat([dg.group_table(f, by) for by in ("isup", "tissue_bin", "share_bin", "has_mask", "fold_s")], ignore_index=True)
    conf = []
    for pv in ("karolinska", "radboud"):
        for k in ("F2", "A", "B"):
            c = dg.confusion(f[f.provider == pv], k)
            for i in range(6):
                for j in range(6):
                    conf.append({"provider": pv, "model": k, "isup": i, "pred": j, "n": int(c[i, j])})
    f.to_csv(files["oof_features"], index=False)
    g.to_csv(files["error_by_group"], index=False)
    pd.DataFrame(conf).to_csv(files["confusion"], index=False)
    cols = ["by", "group", "provider", "n", "acc_F2", "acc_A", "acc_B", "bias_F2", "bias_A", "bias_B", "A-F2", "A-F2_lo",
            "A-F2_hi", "B-F2", "B-F2_lo", "B-F2_hi"]
    print(g[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
