"""Write data/exclude.csv and data/low_tissue.csv from data/tiles/manifest.csv.

- exclude.csv: slides removed from training (with reason). Only the all-white slide.
- low_tissue.csv: list only (not excluded) of slides with < LOW tissue tiles (mean < 240).

Usage: uv run python scripts/make_lists.py
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXCLUDE = {
    "3790f55cad63053e956fb73027179707":
        "원본 TIFF가 모든 level에서 완전한 흰색(min=max=255), 조직 타일 0장",
}
LOW = 10


def write_new(df: pd.DataFrame, path: Path):
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")
    df.to_csv(path, index=False)
    print(f"wrote {path} ({len(df)} rows)")


def main():
    man = pd.read_csv(ROOT / "data" / "tiles" / "manifest.csv", keep_default_na=False)
    cols = ["image_id", "data_provider", "isup_grade", "gleason_score"]

    ex = man[man.image_id.isin(EXCLUDE)][cols].copy()
    assert len(ex) == len(EXCLUDE), "exclude id not found in manifest"
    ex["reason"] = ex.image_id.map(EXCLUDE)
    write_new(ex, ROOT / "data" / "exclude.csv")

    low = man[man.n_info240_mode0 < LOW][cols + ["n_info_mode0", "n_info240_mode0",
                                                 "n_info240_mode2", "level_h", "level_w"]]
    low = low.sort_values("n_info240_mode0").reset_index(drop=True)
    low["in_exclude"] = low.image_id.isin(EXCLUDE)
    write_new(low, ROOT / "data" / "low_tissue.csv")


if __name__ == "__main__":
    main()
