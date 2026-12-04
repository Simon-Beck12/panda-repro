"""Mask statistics of every train.csv slide (notebook 22). Mask level 2 only; refuses to overwrite.

Outputs:
  full run     : outputs/mask_eda/mask_stats.csv (one row per train.csv slide, excluded flag from data/exclude.csv)
  --sample N   : outputs/mask_eda/sample/mask_stats_sampleN.csv (first N rows of train.csv after a seed 42 shuffle)
  both         : a line appended to outputs/mask_eda/run_times.csv (run, n, failures, seconds, workers)
A slide that raises is kept with its error text in the error column and counted as a failure.
Usage: uv run python scripts/mask_stats.py [--sample 100] [--workers 16]
"""

import argparse
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from panda_repro import eda_mask as em

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/mask_eda"


def _one(job):
    image_id, provider, isup, gleason = job
    try:
        return {**em.slide_stats(ROOT, image_id, provider, int(isup), gleason), "error": ""}
    except Exception:
        return {**dict.fromkeys(em.COLUMNS), "image_id": image_id, "provider": provider, "isup": isup,
                "gleason_score": gleason, "error": traceback.format_exc(limit=1).strip().splitlines()[-1]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    t = pd.read_csv(ROOT / "data/train.csv", keep_default_na=False)
    if args.sample:
        t = t.sample(frac=1, random_state=em.SEED).head(args.sample)
        out, run = OUT / "sample" / f"mask_stats_sample{args.sample}.csv", f"sample{args.sample}"
    else:
        out, run = OUT / "mask_stats.csv", "full"
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    jobs = list(zip(t.image_id, t.data_provider, t.isup_grade, t.gleason_score))
    t0 = time.time()
    with Pool(args.workers) as pool:
        rows = pool.map(_one, jobs, chunksize=8)
    sec = time.time() - t0
    s = pd.DataFrame(rows, columns=em.COLUMNS + ["error"])
    s.insert(4, "excluded", s.image_id.isin(set(pd.read_csv(ROOT / "data/exclude.csv").image_id)))
    out.parent.mkdir(parents=True, exist_ok=True)
    s.to_csv(out, index=False)
    fail = int((s.error != "").sum())
    log = OUT / "run_times.csv"
    pd.DataFrame([{"run": run, "n": len(s), "failures": fail, "seconds": round(sec, 1), "workers": args.workers}]).to_csv(
        log, mode="a", header=not log.exists(), index=False)
    print(f"{run}: {len(s)} rows, {fail} failures, {sec:.1f} s, {args.workers} workers -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
