"""Score the segmentation auxiliary OOF (outputs/model2_seg/seg_oof.csv) against final_2 and in ensemble (a).

Outputs (refuse to overwrite), all in outputs/model2_seg/:
  oof_compare.csv  image_id, fold, provider, isup, kept, raw_* and pred_* (F2, S, C1, A, AS)
  qwk_table.csv    QWK with 95% paired slide-bootstrap intervals, slide set x provider x model
  diff_table.csv   paired differences S - F2, AS - A, AS - S, AS - C1 with 95% intervals
  qwk_per_fold.csv QWK per fold and provider, F2 and S
  change_table.csv slides whose grade changed from F2 to S
  curves.csv       per-epoch log.csv of the 5 folds, F2 and S
Usage: uv run python scripts/seg_summary.py
"""

from pathlib import Path

import pandas as pd

from panda_repro import seg_eval as se

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "model2_seg"


def main():
    names = ("oof_compare", "qwk_table", "diff_table", "qwk_per_fold", "change_table", "curves")
    files = {k: OUT / f"{k}.csv" for k in names}
    for p in files.values():
        if p.exists():
            raise SystemExit(f"refusing to overwrite {p}")
    read = lambda p: pd.read_csv(ROOT / "outputs" / p)
    removed = set(read("model2/noise_removed_final2_rad13_08_ka15_10.csv").image_id)
    m = se.build(read("model1_c1/oof_tta_all_10615.csv"), read("model2_final2/final2_oof.csv"),
                 read("model2_seg/seg_oof.csv"), removed)
    score, diff = se.tables(m)
    cur = se.curves({"F2": "outputs/model2_final2/final2_fold{f}_seed1222_ep30",
                     "S": "outputs/model2_seg/seg_fold{f}_seed1222_ep30"}, ROOT)
    tables = {"oof_compare": m, "qwk_table": score, "diff_table": diff, "qwk_per_fold": se.fold_table(m),
              "change_table": se.change_table(m), "curves": cur}
    for k, t in tables.items():
        t.to_csv(files[k], index=False)
        if k not in ("oof_compare", "curves"):
            print(f"== {k}\n{t.round(4).to_string(index=False)}")


if __name__ == "__main__":
    main()
