"""OOF averages 0.5 : 0.5, no retraining: (a) C1 + final_2, (b) C0 + final_2, next to C0, C1 and final_2 alone.

Outputs (refuse to overwrite), all in outputs/ensemble/:
  oof_avg.csv     image_id, fold, provider, isup, raw_* and pred_* (C0, C1, F2, A, B)
  qwk_table.csv   QWK with 95% slide-bootstrap interval, slides 1 grade off and >= 2 grades off, per provider
  diff_table.csv  paired QWK differences with 95% intervals
  error_corr.csv  correlation of raw errors with final_2 (added after the result was seen)
Usage: uv run python scripts/ensemble_oof.py [--corr-only]   # --corr-only: error_corr.csv from an existing oof_avg.csv
"""

import argparse
from pathlib import Path

import pandas as pd

from panda_repro.ensemble import build, error_corr, n_rounding_ties, tables

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "ensemble"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corr-only", action="store_true")
    args = ap.parse_args()
    files = {k: OUT / f"{k}.csv" for k in ("oof_avg", "qwk_table", "diff_table", "error_corr")}
    for p in ([files["error_corr"]] if args.corr_only else files.values()):
        if p.exists():
            raise SystemExit(f"refusing to overwrite {p}")
    if args.corr_only:
        corr = error_corr(pd.read_csv(files["oof_avg"]))
        corr.to_csv(files["error_corr"], index=False)
        print(corr.round(4).to_string(index=False))
        return
    read = lambda p: pd.read_csv(ROOT / "outputs" / p)
    m = build(read("model1/oof_tta_all_10615.csv"), read("model1_c1/oof_tta_all_10615.csv"),
              read("model2_final2/final2_oof.csv"))
    score, diff = tables(m)
    OUT.mkdir(parents=True, exist_ok=True)
    m.to_csv(files["oof_avg"], index=False)
    score.to_csv(files["qwk_table"], index=False)
    diff.to_csv(files["diff_table"], index=False)
    corr = error_corr(m)
    corr.to_csv(files["error_corr"], index=False)
    print(f"{len(m)} slides; grades that differ with np.round: {n_rounding_ties(m)}")
    print(score.drop(columns="key").round(4).to_string(index=False))
    print(diff.round(4).to_string(index=False))
    print(corr.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
