"""Group slides by level-2 phash similarity and write data/folds.csv (never overwrites).

Groups: phash 64-bit, hamming <= 6 (similarity >= 0.90), connected components.
Folds:  StratifiedGroupKFold(5, shuffle, seed 42), stratified by isup_grade x data_provider.
Stops without writing if any grade's share differs by more than MAX_GAP %p across folds.

Usage: uv run python scripts/make_folds.py
"""

import json
from pathlib import Path

import pandas as pd

from panda_repro.folds import assign_folds, group_stats, make_groups, max_ratio_gap

ROOT = Path(__file__).resolve().parents[1]
MAX_GAP = 2.0


def main():
    out = ROOT / "data" / "folds.csv"
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    feat = pd.read_csv(ROOT / "data" / "slide_features.csv", keep_default_na=False)
    groups, pairs, max_dist = make_groups(feat)
    folds = assign_folds(feat, groups)
    stats = group_stats(groups) | {"pairs": len(pairs), "max_dist": max_dist,
                                   "isup_gap_pp": round(max_ratio_gap(folds, "isup"), 3),
                                   "provider_gap_pp": round(max_ratio_gap(folds, "provider"), 3),
                                   "fold_sizes": folds.fold.value_counts().sort_index().tolist()}
    # a group must never span two folds
    assert folds.groupby("group").fold.nunique().max() == 1
    print(json.dumps(stats, indent=1))
    if stats["isup_gap_pp"] > MAX_GAP:
        raise SystemExit(f"isup gap {stats['isup_gap_pp']}%p > {MAX_GAP}%p: not writing")
    folds.to_csv(out, index=False)
    print(f"wrote {out} ({len(folds)} rows)")


if __name__ == "__main__":
    main()
