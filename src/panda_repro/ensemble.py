"""0.5 : 0.5 OOF average of Model 1 (C0 or C1) and Model 2 final_2, no retraining.

Original submission (submitted_notebook.ipynb cells 22-24): value = 0.5 * Model 1 raw + 0.5 * Model 2 raw, then
np.round. Here the raw values are the OOF `probs_raw` (fp32, mode 0 + mode 2 average, 12 TTA views) and the grade is
the count of thresholds 0.5 ... 4.5 <= value; the two rules differ only for values that are exactly k + 0.5 with k even.
Difference from the submission: there Model 1 = (fold 0 + mean of 5 folds) / 2 and final_2 = 3 folds on test slides,
while an OOF value comes from the single fold model that did not train on the slide.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from panda_repro.metrics import qwk

THRESH = np.array([0.5, 1.5, 2.5, 3.5, 4.5])
GROUPS = (None, "karolinska", "radboud")
NAMES = {"C0": "C0 (Model 1, 원래 라벨)", "C1": "C1 (Model 1, 440장 제거)", "F2": "final_2",
         "A": "(a) C1 + final_2 0.5:0.5", "B": "(b) C0 + final_2 0.5:0.5"}
PAIRS = [("A", "C1"), ("A", "F2"), ("B", "C0"), ("B", "F2"), ("A", "B"), ("C1", "C0")]


def to_grade(v) -> np.ndarray:
    return (np.asarray(v)[:, None] >= THRESH).sum(1)


def build(c0: pd.DataFrame, c1: pd.DataFrame, f2: pd.DataFrame) -> pd.DataFrame:
    """One row per slide: raw_<model> and pred_<model> for C0, C1, F2, A = C1+F2, B = C0+F2."""
    m = f2[["image_id", "fold", "provider", "isup", "probs_raw"]].rename(columns={"probs_raw": "raw_F2"})
    for k, d in (("C0", c0), ("C1", c1)):
        m = m.merge(d[["image_id", "fold", "isup", "probs_raw"]].rename(
            columns={"probs_raw": f"raw_{k}", "isup": "isup_o", "fold": "fold_o"}), on="image_id", validate="one_to_one")
        if len(m) != len(f2) or len(d) != len(f2) or not ((m.isup == m.isup_o) & (m.fold == m.fold_o)).all():
            raise ValueError(f"{k} and final_2 OOFs do not cover the same slides, labels and folds")
        m = m.drop(columns=["isup_o", "fold_o"])
    m["raw_A"] = 0.5 * m.raw_C1 + 0.5 * m.raw_F2
    m["raw_B"] = 0.5 * m.raw_C0 + 0.5 * m.raw_F2
    for k in NAMES:
        m[f"pred_{k}"] = to_grade(m[f"raw_{k}"])
    return m


def n_rounding_ties(m: pd.DataFrame) -> int:
    """Slides whose grade would differ with the original np.round (any of the five columns)."""
    return int(sum((np.round(m[f"raw_{k}"]) != m[f"pred_{k}"]).sum() for k in NAMES))


def boot_qwk(d: pd.DataFrame, n: int = 1000, seed: int = 0) -> dict:
    """model -> n bootstrap QWKs; every model is scored on the same resampled slides (paired)."""
    rng = np.random.default_rng(seed)
    y, p = d.isup.values, {k: d[f"pred_{k}"].values for k in NAMES}
    out = {k: np.empty(n) for k in NAMES}
    for i in range(n):
        s = rng.integers(0, len(d), len(d))
        for k in NAMES:
            out[k][i] = qwk(y[s], p[k][s], 6)
    return out


def tables(m: pd.DataFrame, n_boot: int = 1000) -> tuple[pd.DataFrame, pd.DataFrame]:
    score, diff = [], []
    for pv in GROUPS:
        d = m if pv is None else m[m.provider == pv]
        boot = boot_qwk(d, n_boot)
        q = {k: qwk(d.isup, d[f"pred_{k}"], 6) for k in NAMES}
        for k, name in NAMES.items():
            err = (d.isup - d[f"pred_{k}"]).abs()
            lo, hi = np.percentile(boot[k], [2.5, 97.5])
            score.append({"provider": pv or "전체", "key": k, "model": name, "n": len(d), "qwk": q[k], "ci_lo": lo,
                          "ci_hi": hi, "n_err1": int((err == 1).sum()), "n_err2plus": int((err >= 2).sum()),
                          "accuracy": (err == 0).mean()})
        for a, b in PAIRS:
            lo, hi = np.percentile(boot[a] - boot[b], [2.5, 97.5])
            diff.append({"provider": pv or "전체", "a": NAMES[a], "b": NAMES[b], "n": len(d), "diff": q[a] - q[b],
                         "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(score), pd.DataFrame(diff)


def error_corr(m: pd.DataFrame) -> pd.DataFrame:
    """Correlation of raw errors (probs_raw - label) with final_2, and mean raw error per model."""
    rows = []
    for pv in GROUPS:
        d = m if pv is None else m[m.provider == pv]
        e = {k: d[f"raw_{k}"] - d.isup for k in ("C0", "C1", "F2")}
        rows.append({"provider": pv or "전체", "n": len(d), "corr_C0_F2": np.corrcoef(e["C0"], e["F2"])[0, 1],
                     "corr_C1_F2": np.corrcoef(e["C1"], e["F2"])[0, 1],
                     **{f"mean_err_{k}": v.mean() for k, v in e.items()}})
    return pd.DataFrame(rows)
