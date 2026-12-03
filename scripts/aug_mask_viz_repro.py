"""Reproduction check of scripts/aug_mask_viz_stats.py (notebook 23). Refuses to overwrite.

Compares slide_stats_n20.csv with slide_stats_n20_rerun.csv (and the tile files) cell by cell, and the first run with the
same 20 slides of the 600-slide run. The 'seconds' column (wall time per slide) is left out: it is not a result.
Writes outputs/aug_mask_viz/repro_check.csv (cells compared as text).
--values writes repro_check_values.csv instead: numeric columns compared as numbers (10 == 10.0, nan == nan), others
as text. Added because the 600-slide file stores the count columns as floats (its 6 no-mask slides are empty).
Usage: uv run python scripts/aug_mask_viz_repro.py [--values]
"""

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/aug_mask_viz"
SKIP = ["seconds"]


def _read(name):
    return pd.read_csv(OUT / name, keep_default_na=False, dtype=str)


def compare(a: pd.DataFrame, b: pd.DataFrame, name: str) -> dict:
    a, b = a.drop(columns=SKIP, errors="ignore"), b.drop(columns=SKIP, errors="ignore")
    same_shape = a.shape == b.shape and list(a.columns) == list(b.columns)
    diff = int((a.values != b.values).sum()) if same_shape else -1
    return {"비교": name, "행": len(a), "칸": a.shape[1], "모양 같음": same_shape, "다른 칸 수": diff,
            "완전히 같음": same_shape and diff == 0}


def _same_values(a: pd.Series, b: pd.Series) -> pd.Series:
    x, y = pd.to_numeric(a.replace("", "nan"), errors="coerce"), pd.to_numeric(b.replace("", "nan"), errors="coerce")
    numeric = x.notna() | (a.replace("", "nan") == "nan")
    numeric &= y.notna() | (b.replace("", "nan") == "nan")
    if numeric.all():
        return (x == y) | (x.isna() & y.isna())
    return a == b


def compare_values(a: pd.DataFrame, b: pd.DataFrame, name: str) -> dict:
    a, b = a.drop(columns=SKIP, errors="ignore").reset_index(drop=True), b.drop(columns=SKIP, errors="ignore").reset_index(drop=True)
    same_shape = a.shape == b.shape and list(a.columns) == list(b.columns)
    diff = int(sum((~_same_values(a[c], b[c])).sum() for c in a.columns)) if same_shape else -1
    return {"비교": name, "행": len(a), "칸": a.shape[1], "모양 같음": same_shape, "값이 다른 칸 수": diff,
            "값이 모두 같음": same_shape and diff == 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--values", action="store_true")
    args = ap.parse_args()
    global compare
    if args.values:
        compare = compare_values
    out = OUT / ("repro_check_values.csv" if args.values else "repro_check.csv")
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    s20, s20r, s600 = _read("slide_stats_n20.csv"), _read("slide_stats_n20_rerun.csv"), _read("slide_stats.csv")
    t20, t20r, t600 = _read("tile_stats_n20.csv"), _read("tile_stats_n20_rerun.csv"), _read("tile_stats.csv")
    ids = list(s20.image_id)
    rows = [compare(s20, s20r, "슬라이드 표: 20장 1차 대 재실행"), compare(t20, t20r, "타일 표: 20장 1차 대 재실행"),
            compare(s20, s600.head(20), "슬라이드 표: 20장 1차 대 600장 실행의 같은 20장"),
            compare(t20, t600[t600.image_id.isin(ids)].reset_index(drop=True), "타일 표: 20장 1차 대 600장 실행의 같은 20장")]
    t = pd.DataFrame(rows)
    t.to_csv(out, index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
