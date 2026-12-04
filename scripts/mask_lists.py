"""Lists and checks derived from outputs/mask_eda/mask_stats.csv (notebook 22). Refuses to overwrite.

Writes to outputs/mask_eda/:
  anomaly_levels.csv / anomaly_shape.csv / anomaly_channels.csv / anomaly_values.csv / empty_masks.csv
  label_mismatch.csv   ISUP 0 with cancer pixels, ISUP >= 1 with no cancer pixel (both centers)
  examples.csv         1 slide per (center, ISUP), seed 42, for the overlay figure
  subset_3768.csv      image_ids of outputs/review_rad/metrics.csv with a mask (the earlier 3,768 slides)
  repro_check.csv      radboud mask ISUP vs label: all radboud masks and the 3,768 subset (expected 3,040 / 3,768)
  gleason_match.csv    radboud train.csv gleason_score vs mask gleason ('negative' and '0+0' both negative)
Usage: uv run python scripts/mask_lists.py
"""

from pathlib import Path

import pandas as pd

from panda_repro import eda_mask as em

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/mask_eda"
NAMES = ["anomaly_levels", "anomaly_shape", "anomaly_channels", "anomaly_values", "empty_masks", "label_mismatch",
         "examples", "subset_3768", "repro_check", "gleason_match"]


def main():
    exist = [n for n in NAMES if (OUT / f"{n}.csv").exists()]
    if exist:
        raise SystemExit(f"refusing to overwrite {exist}")
    s = em.load_stats_csv(OUT / "mask_stats.csv")
    m = pd.read_csv(ROOT / "outputs/review_rad/metrics.csv")
    sub_ids = m.loc[m["mask"].astype(bool), "image_id"]
    sub = s[s.image_id.isin(set(sub_ids))]
    out = {**em.anomaly_lists(s), "label_mismatch": em.label_mismatch(s), "examples": em.pick_examples(s),
           "subset_3768": sub_ids.sort_values().to_frame(),
           "repro_check": pd.DataFrame([em.match_summary(s, "radboud 마스크 전체"), em.match_summary(sub, "노트북 20의 3,768장")]),
           "gleason_match": em.gleason_match(s)}
    for n in NAMES:
        out[n].to_csv(OUT / f"{n}.csv", index=False)
        print(f"{n}: {len(out[n])} rows")
    print(out["repro_check"].to_string(index=False))


if __name__ == "__main__":
    main()
