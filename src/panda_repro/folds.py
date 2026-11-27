"""Duplicate groups from phash similarity and group-aware stratified folds."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from panda_repro.slides import connected_groups, hashes_from_hex, similarity_pairs

MIN_SIM = 0.90   # 1 - hamming/64 >= 0.90  <=>  hamming <= 6
N_SPLITS = 5
SEED = 42


def make_groups(feat: pd.DataFrame, min_sim: float = MIN_SIM):
    """Group id per row (connected components of similar pairs) and the pair list."""
    hashes = hashes_from_hex(feat.phash)
    pairs, max_dist = similarity_pairs(hashes, min_sim)
    return connected_groups(len(feat), pairs), pairs, max_dist


def group_stats(groups: np.ndarray) -> dict:
    sizes = np.bincount(groups)
    multi = sizes[sizes > 1]
    return {"groups_total": int(len(sizes)), "groups_multi": int(len(multi)),
            "slides_in_multi": int(multi.sum()), "max_group": int(sizes.max()),
            "groups_over_20": int((sizes > 20).sum())}


def assign_folds(feat: pd.DataFrame, groups: np.ndarray, n_splits: int = N_SPLITS,
                 seed: int = SEED) -> pd.DataFrame:
    """StratifiedGroupKFold stratified by isup_grade x data_provider."""
    y = feat.data_provider + "_" + feat.isup_grade.astype(str)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold = np.full(len(feat), -1)
    for k, (_, va) in enumerate(sgkf.split(feat, y, groups)):
        fold[va] = k
    return pd.DataFrame({"image_id": feat.image_id.values, "fold": fold, "group": groups,
                         "provider": feat.data_provider.values,
                         "isup": feat.isup_grade.values})


def fold_ratio_table(folds: pd.DataFrame, col: str) -> pd.DataFrame:
    """Percentage of each `col` value within each fold (rows: fold)."""
    return pd.crosstab(folds.fold, folds[col], normalize="index") * 100


def max_ratio_gap(folds: pd.DataFrame, col: str) -> float:
    """Largest (max - min) across folds of a value's percentage, in %p."""
    t = fold_ratio_table(folds, col)
    return float((t.max() - t.min()).max())
