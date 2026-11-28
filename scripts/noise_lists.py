"""Make the two noise-removal lists from outputs/model2/final1_oof.csv and the summary tables.

Outputs (refuse to overwrite), all in outputs/model2/:
  noise_removed_model1_thresh16.csv          removed slides for Model 1 (gap > 1.6)
  noise_removed_final2_rad13_08_ka15_10.csv  removed slides for final_2 (provider x grade thresholds)
  noise_removal_table.csv                    counts / rates (total, provider, ISUP) vs the original report
  final1_qwk_per_fold.csv                    QWK per fold: last-epoch validation (mode 0, no TTA) and OOF (2 mode x TTA 12)
Usage: uv run python scripts/noise_lists.py
"""

from pathlib import Path

import pandas as pd

from panda_repro.metrics import qwk
from panda_repro.noise import removal_table, removed_final2, removed_model1

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "model2"


def main():
    files = {k: OUT / k for k in ("noise_removed_model1_thresh16.csv", "noise_removed_final2_rad13_08_ka15_10.csv",
                                   "noise_removal_table.csv", "final1_qwk_per_fold.csv")}
    for p in files.values():
        if p.exists():
            raise SystemExit(f"refusing to overwrite {p}")
    oof = pd.read_csv(OUT / "final1_oof.csv")
    r1, r2 = removed_model1(oof), removed_final2(oof)
    cols = ["image_id", "fold", "provider", "isup", "gleason_score", "probs_raw", "gap"]
    r1[cols].to_csv(files["noise_removed_model1_thresh16.csv"], index=False)
    r2[cols + ["threshold"]].to_csv(files["noise_removed_final2_rad13_08_ka15_10.csv"], index=False)
    table = pd.concat([removal_table(oof, r1, "model1"), removal_table(oof, r2, "final2")], ignore_index=True)
    table.to_csv(files["noise_removal_table.csv"], index=False)

    rows = []
    for f, d in oof.groupby("fold"):
        last = pd.read_csv(ROOT / f"outputs/model2/final1_fold{f}_seed1222_ep30/log.csv").iloc[-1]
        r = {"fold": f, "n": len(d), "val_qwk_last_epoch": last.qwk, "val_qwk_k": last.qwk_k, "val_qwk_r": last.qwk_r,
             "oof_qwk_tta": qwk(d.isup, d.pred, 6)}
        for pv, dp in d.groupby("provider"):
            r[f"oof_qwk_{pv}"] = qwk(dp.isup, dp.pred, 6)
        rows.append(r)
    rows.append({"fold": "all", "n": len(oof), "oof_qwk_tta": qwk(oof.isup, oof.pred, 6),
                 **{f"oof_qwk_{pv}": qwk(dp.isup, dp.pred, 6) for pv, dp in oof.groupby("provider")}})
    per_fold = pd.DataFrame(rows)
    per_fold.to_csv(files["final1_qwk_per_fold.csv"], index=False)
    print(per_fold.round(4).to_string(index=False))
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
