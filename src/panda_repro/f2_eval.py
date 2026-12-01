"""final_2 vs final_1 OOF scoring on the same slides.

Both OOFs: fp32, mode 0 + mode 2 average, 12 TTA views, thresholds 0.5 ... 4.5, original train.csv labels, the five
folds pooled and scored once. The kept set (final_2 removal list) was chosen with the final_1 OOF itself, so scores on
it favour final_1 and scores on the removed set are against it (selection bias). `posthoc_table` repeats the choice
with Model 1 OOFs; that analysis was added after the result had been seen.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from panda_repro.metrics import qwk
from panda_repro.noise import THRESH_KA, THRESH_RAD

PROVIDERS = (None, "karolinska", "radboud")


def merge_oofs(f1: pd.DataFrame, f2: pd.DataFrame, removed_ids: set) -> pd.DataFrame:
    m = f1.merge(f2[["image_id", "isup", "probs_raw", "pred"]], on="image_id", suffixes=("_1", "_2"),
                 validate="one_to_one")
    if len(m) != len(f1) or len(m) != len(f2) or not (m.isup_1 == m.isup_2).all():
        raise ValueError("the two OOFs do not cover the same slides and labels")
    m = m.rename(columns={"isup_1": "isup"}).drop(columns="isup_2")
    return m.assign(kept=~m.image_id.isin(removed_ids))


def boot_ci(d: pd.DataFrame, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% slide-bootstrap interval of QWK(final_2) - QWK(final_1); phash groups are ignored."""
    rng = np.random.default_rng(seed)
    y, p, q = d.isup.values, d.pred_1.values, d.pred_2.values
    x = []
    for _ in range(n):
        i = rng.integers(0, len(d), len(d))
        x.append(qwk(y[i], q[i], 6) - qwk(y[i], p[i], 6))
    lo, hi = np.percentile(x, [2.5, 97.5])
    return float(lo), float(hi)


def score_row(d: pd.DataFrame, ci: bool = True) -> dict:
    a, b = qwk(d.isup, d.pred_1, 6), qwk(d.isup, d.pred_2, 6)
    r = {"n": len(d), "qwk_final1": a, "qwk_final2": b, "diff": b - a}
    if ci:
        r["ci_lo"], r["ci_hi"] = boot_ci(d)
    return r


def main_table(m: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, d in (("전체", m), ("남은 장", m[m.kept]), ("제거한 장", m[~m.kept])):
        for pv in PROVIDERS:
            e = d if pv is None else d[d.provider == pv]
            rows.append({"slides": name, "provider": pv or "전체", **score_row(e)})
    return pd.DataFrame(rows)


def fold_table(m: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([{"fold": f, "slides": name, **score_row(d, ci=False)}
                         for f, g in m.groupby("fold")
                         for name, d in (("전체", g), ("남은 장", g[g.kept]))])


def kept_by(m: pd.DataFrame, other: pd.DataFrame, col: str) -> pd.DataFrame:
    """Slides whose |label - other model's value| is within the final_2 provider x grade thresholds."""
    z = m.merge(other[["image_id", col]].rename(columns={col: "other"}), on="image_id", validate="one_to_one")
    th = np.where(z.provider == "radboud", np.take(THRESH_RAD, z.isup), np.take(THRESH_KA, z.isup))
    return z[(z.isup - z.other).abs() <= th]


def posthoc_table(m: pd.DataFrame, others: dict) -> pd.DataFrame:
    """others: name -> (OOF, value column)."""
    return pd.DataFrame([{"chosen_by": k, **score_row(kept_by(m, o, c))} for k, (o, c) in others.items()])


def error_table(m: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, d in (("전체", m), ("남은 장", m[m.kept])):
        for pv in PROVIDERS:
            e = d if pv is None else d[d.provider == pv]
            for k in (1, 2):
                err = (e.isup - e[f"pred_{k}"]).abs()
                rows.append({"slides": name, "provider": pv or "전체", "model": f"final_{k}", "n": len(e),
                             "accuracy": (err == 0).mean(), "mae_raw": (e.isup - e[f"probs_raw_{k}"]).abs().mean(),
                             "mse_pred": (err ** 2).mean(), "n_err1": int((err == 1).sum()),
                             "n_err2": int((err == 2).sum()), "n_err3plus": int((err >= 3).sum())})
    return pd.DataFrame(rows)
