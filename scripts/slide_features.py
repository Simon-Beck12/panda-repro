"""Compute level-2 slide features (phash, ink ratios) for all train slides.

Output: data/slide_features.csv (refuses to overwrite)
Usage:  uv run python scripts/slide_features.py --workers 16
"""

import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from panda_repro.slides import ink_ratios, phash_int, read_level

ROOT = Path(__file__).resolve().parents[1]


def work(args):
    image_id, img_dir, level = args
    t0 = time.perf_counter()
    rec = {"image_id": image_id}
    try:
        img = read_level(img_dir / f"{image_id}.tiff", level)
        rec["l2_h"], rec["l2_w"] = img.shape[:2]
        rec["phash"] = f"{phash_int(img):016x}"
        rec.update({f"ink_{k}" if k != "fg_frac" else k: round(float(v), 6)
                    for k, v in ink_ratios(img).items()})
        rec["error"] = ""
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
    rec["seconds"] = round(time.perf_counter() - t0, 3)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", type=int, default=2)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default=str(ROOT / "data" / "slide_features.csv"))
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    train = pd.read_csv(ROOT / "data" / "train.csv")
    jobs = [(i, ROOT / "data" / "train_images", args.level) for i in train.image_id]

    t0 = time.perf_counter()
    with Pool(args.workers) as pool:
        recs = list(pool.imap_unordered(work, jobs, chunksize=8))
    wall = time.perf_counter() - t0

    df = train.merge(pd.DataFrame(recs), on="image_id")
    df.to_csv(out, index=False)
    n_fail = int((df.error != "").sum())
    print(f"slides={len(df)} failed={n_fail} wall_s={wall:.1f} -> {out}")
    if n_fail:
        print(df[df.error != ""][["image_id", "error"]].to_string(index=False))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
