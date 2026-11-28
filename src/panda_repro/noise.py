"""Label-noise removal from final_1 OOF predictions (original src/data_process/s12_remove_noise_by_local_preds.py).

gap = |isup_grade - probs_raw|
  Model 1 list : remove gap > 1.6                                   (s12 remove_noisy, 8-12, 84-87)
  final_2 list : per provider and grade                              (s12 remove_noisy3, 15-55, 89-98)
                 radboud    [1.3, 0.8, 0.8, 0.8, 0.8, 1.3]
                 karolinska [1.5, 1.0, 1.0, 1.0, 1.0, 1.5]
Removed slides leave the training CSV, so they are dropped from both training and validation folds.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

THRESH_MODEL1 = 1.6
THRESH_RAD = [1.3, 0.8, 0.8, 0.8, 0.8, 1.3]
THRESH_KA = [1.5, 1.0, 1.0, 1.0, 1.0, 1.5]

# Reported by the original team (team_PND_documentation.pdf; input/train-5kfold_remove_noisy_by_0622_rad_13_08_ka_15_10.csv)
ORIGINAL = {
    "model1": {"total": 596, "radboud": 445, "karolinska": 151, "n": 10616, "pct": 5.614167294649586,
               "source": "team_PND_documentation.pdf (Gap Threshold = 1.6)"},
    "final2": {"total": 1488, "radboud": 1153, "karolinska": 335, "n": 10616, "pct": 14.02,
               "source": "input/train-5kfold_remove_noisy_by_0622_rad_13_08_ka_15_10.csv (0622 preds, final sub)"},
}


def add_gap(oof: pd.DataFrame) -> pd.DataFrame:
    return oof.assign(gap=(oof.isup - oof.probs_raw).abs())


def removed_model1(oof: pd.DataFrame, thresh: float = THRESH_MODEL1) -> pd.DataFrame:
    d = add_gap(oof)
    return d[d.gap > thresh].reset_index(drop=True)


def removed_final2(oof: pd.DataFrame, rad=THRESH_RAD, ka=THRESH_KA) -> pd.DataFrame:
    d = add_gap(oof)
    th = np.where(d.provider == "radboud", np.take(rad, d.isup), np.take(ka, d.isup))
    return d[d.gap > th].assign(threshold=th[d.gap > th]).reset_index(drop=True)


def removal_table(oof: pd.DataFrame, removed: pd.DataFrame, name: str) -> pd.DataFrame:
    """Counts and rates: total, per provider, per ISUP, next to the original report where available."""
    rows = [{"list": name, "group": "전체", "n": len(oof), "removed": len(removed)}]
    for pv in ("karolinska", "radboud"):
        rows.append({"list": name, "group": pv, "n": int((oof.provider == pv).sum()),
                     "removed": int((removed.provider == pv).sum())})
    for g in range(6):
        rows.append({"list": name, "group": f"ISUP {g}", "n": int((oof.isup == g).sum()),
                     "removed": int((removed.isup == g).sum())})
    t = pd.DataFrame(rows)
    t["pct"] = (100 * t.removed / t.n).round(2)
    o = ORIGINAL.get(name)
    if o:
        t["original_removed"] = t.group.map({"전체": o["total"], "karolinska": o["karolinska"], "radboud": o["radboud"]})
        t["original_pct"] = (100 * t.original_removed / t.group.map(
            {"전체": o["n"], "karolinska": 5456, "radboud": 5160})).round(2)
        t["ratio_vs_original"] = (t.pct / t.original_pct).round(2)
    return t
