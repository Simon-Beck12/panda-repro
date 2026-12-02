"""Two-stage blind review sheet and bootstrap intervals for the radboud error review (notebook 21). New files only.

Stage 1: thumbnail | Model 2 mosaic (no mask). Stage 2: thumbnail | mask overlay | mosaic, i.e. the rows already in
data/review_rad/blind/ (notebook 20), not rendered again. Same review ids, order and answer key as notebook 20.
Outputs (refuses to overwrite):
  data/review_rad/stage1/R01.jpg ...            stage 1 rows, 512 px panels
  outputs/review_rad/ratings_template_v2.csv    label_suspect_stage1 / label_suspect_stage2 columns
  outputs/review_rad/bootstrap_diff.csv         error - control differences with 95% bootstrap intervals
Usage: uv run python scripts/review_rad_stage.py [--workers 16]
"""

import argparse
from multiprocessing import Pool
from pathlib import Path

import cv2
import pandas as pd

from panda_repro import review_rad as rr
from panda_repro.tiles_m2 import open_cache

ROOT = Path(__file__).resolve().parents[1]
OUT, ST1 = ROOT / "outputs/review_rad", ROOT / "data/review_rad/stage1"
_cache = None


def _init():
    global _cache
    _cache = open_cache(ROOT / "data/cache", 0)


def _render(job):
    image_id, row, title, path = job
    img = rr.review_row(ROOT, image_id, _cache[row], title, with_mask=False)
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    files = [OUT / "ratings_template_v2.csv", OUT / "bootstrap_diff.csv", ST1]
    for p in files:
        if p.exists():
            raise SystemExit(f"refusing to overwrite {p}")
    key = pd.read_csv(OUT / "answer_key.csv")[["review_id", "image_id"]]
    rows = key.merge(pd.read_csv(ROOT / "data/cache/index.csv")[["image_id", "row"]], on="image_id", validate="one_to_one")
    assert rows.review_id.tolist() == key.review_id.tolist()
    m = pd.read_csv(OUT / "metrics.csv")
    t = rr.diff_table(m)
    ST1.mkdir()
    with Pool(args.workers, initializer=_init) as pool:
        pool.map(_render, [(r.image_id, r.row, r.review_id, ST1 / f"{r.review_id}.jpg") for r in rows.itertuples()])
    pd.DataFrame({"review_id": key.review_id, "tissue_amount": "", "pen": "", "blur": "", "label_suspect_stage1": "",
                  "label_suspect_stage2": "", "memo": ""}).to_csv(files[0], index=False)
    t.to_csv(files[1], index=False)
    print(t.round(4).to_string(index=False))
    print(f"stage 1 images: {len(list(ST1.glob('R*.jpg')))}")


if __name__ == "__main__":
    main()
