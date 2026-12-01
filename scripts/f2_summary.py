"""Score final_2 OOF against final_1 OOF on the same slides (all 10,615 / kept 9,328 / removed 1,287).

Outputs (refuse to overwrite), all in outputs/model2_final2/:
  qwk_vs_final1.csv   QWK by slide set x provider, difference with a 95% slide-bootstrap interval
  qwk_per_fold.csv    QWK per fold (all / kept)
  qwk_posthoc.csv     post-hoc analysis (added after the result was seen): slides chosen by Model 1 OOFs instead
  error_table.csv     accuracy, MAE and error sizes
  missing_slides.csv  train.csv slides without an OOF value and the reason (data/exclude.csv)
Usage: uv run python scripts/f2_summary.py
"""

from pathlib import Path

import pandas as pd

from panda_repro.f2_eval import error_table, fold_table, main_table, merge_oofs, posthoc_table

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "model2_final2"


def main():
    names = ("qwk_vs_final1", "qwk_per_fold", "qwk_posthoc", "error_table", "missing_slides")
    files = {k: OUT / f"{k}.csv" for k in names}
    for p in files.values():
        if p.exists():
            raise SystemExit(f"refusing to overwrite {p}")
    f2 = pd.read_csv(OUT / "final2_oof.csv")
    removed = set(pd.read_csv(ROOT / "outputs/model2/noise_removed_final2_rad13_08_ka15_10.csv").image_id)
    m = merge_oofs(pd.read_csv(ROOT / "outputs/model2/final1_oof.csv"), f2, removed)
    read = lambda p: pd.read_csv(ROOT / "outputs" / p)
    others = {"C0, mode 0·2 + TTA": (read("model1/oof_tta_all_10615.csv"), "probs_raw"),
              "C0, mode 0, TTA 없음": (read("model1/oof_5fold.csv"), "pred_raw"),
              "C1, mode 0·2 + TTA": (read("model1_c1/oof_tta_all_10615.csv"), "probs_raw")}
    train = pd.read_csv(ROOT / "data/train.csv")
    ex = pd.read_csv(ROOT / "data/exclude.csv")[["image_id", "reason"]]
    missing = train[~train.image_id.isin(f2.image_id)].merge(ex, on="image_id", how="left")
    assert missing.reason.notna().all()
    tables = {"qwk_vs_final1": main_table(m), "qwk_per_fold": fold_table(m), "qwk_posthoc": posthoc_table(m, others),
              "error_table": error_table(m), "missing_slides": missing}
    for k, t in tables.items():
        t.to_csv(files[k], index=False)
        print(f"== {k}\n{t.round(4).to_string(index=False)}")


if __name__ == "__main__":
    main()
