"""Combine per-fold Model 1 runs into 5-fold OOF predictions and QWK tables."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from panda_repro.metrics import qwk

RUN_FMT = "fold{f}_seed{seed}_ep{ep}"


def run_dir(root: Path, fold: int, seed: int = 42, epochs: int = 20) -> Path:
    return Path(root) / "outputs" / "model1" / RUN_FMT.format(f=fold, seed=seed, ep=epochs)


def load_oof(root: Path, folds=range(5), seed: int = 42, epochs: int = 20) -> pd.DataFrame:
    parts = []
    for f in folds:
        o = pd.read_csv(run_dir(root, f, seed, epochs) / "oof.csv")
        assert (o.fold == f).all() and o.epoch.nunique() == 1
        parts.append(o)
    oof = pd.concat(parts, ignore_index=True)
    assert oof.image_id.is_unique
    return oof


def load_logs(root: Path, folds=range(5), seed: int = 42, epochs: int = 20) -> pd.DataFrame:
    return pd.concat([pd.read_csv(run_dir(root, f, seed, epochs) / "log.csv").assign(fold=f) for f in folds],
                     ignore_index=True)


def qwk_row(d: pd.DataFrame) -> dict:
    return {"n": len(d), "qwk": qwk(d.isup, d.pred, 6), "acc_pct": 100 * float((d.isup == d.pred).mean()),
            "mae_raw": float(np.abs(d.isup - d.pred_raw).mean())}


def summary_tables(oof: pd.DataFrame):
    """(overall/provider table, per-fold table with provider QWK)."""
    overall = pd.DataFrame([{"scope": "all", **qwk_row(oof)}] +
                           [{"scope": pv, **qwk_row(d)} for pv, d in oof.groupby("provider")])
    rows = []
    for f, d in oof.groupby("fold"):
        r = {"fold": f, **qwk_row(d)}
        for pv, dp in d.groupby("provider"):
            r[f"qwk_{pv}"] = qwk(dp.isup, dp.pred, 6)
        rows.append(r)
    per_fold = pd.DataFrame(rows)
    return overall, per_fold


def fold_spread(per_fold: pd.DataFrame) -> pd.DataFrame:
    cols = ["qwk", "qwk_karolinska", "qwk_radboud"]
    return pd.DataFrame({"mean": per_fold[cols].mean(), "std": per_fold[cols].std(ddof=1),
                         "min": per_fold[cols].min(), "max": per_fold[cols].max(),
                         "max-min": per_fold[cols].max() - per_fold[cols].min()})
