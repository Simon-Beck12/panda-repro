"""Metrics of the radboud final_2 error group and the error-0 control group, and the blind review sheet (notebook 20).

Outputs (refuses to overwrite):
  outputs/review_rad/metrics.csv           one row per error / control slide (labels included; not for blind review)
  outputs/review_rad/thresholds.json       rules and the blur threshold taken from the control group
  outputs/review_rad/answer_key.csv        review_id -> image_id, group, label, prediction, noise flag (open after rating)
  outputs/review_rad/ratings_template.csv  review_id + empty rating columns (blind)
  data/review_rad/blind/R01.jpg ...        blind rows (thumbnail | mask overlay | Model 2 mosaic), 512 px panels
  data/review_rad/all_415/<image_id>.jpg   the same rows for all 415 error slides (named by image_id, not blind)
Usage: uv run python scripts/review_rad.py [--workers 16]
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from panda_repro import review_rad as rr
from panda_repro.tiles_m2 import open_cache

ROOT = Path(__file__).resolve().parents[1]
OUT, IMG = ROOT / "outputs/review_rad", ROOT / "data/review_rad"
_cache = None


def _init():
    global _cache
    _cache = open_cache(ROOT / "data/cache", 0)


def _metrics(job):
    image_id, row = job
    blur, n_t = rr.blur_score(_cache[row])
    return {"image_id": image_id, "blur": blur, "n_tissue_tiles": n_t, **rr.mask_metrics(ROOT, image_id)}


def _render(job):
    image_id, row, title, path = job
    img = rr.review_row(ROOT, image_id, _cache[row], title)
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return path.name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    if OUT.exists() or IMG.exists():
        raise SystemExit(f"refusing to overwrite {OUT} or {IMG}")
    g = rr.load_groups(ROOT)
    g = g[g.group != ""].reset_index(drop=True)
    idx = pd.read_csv(ROOT / "data/cache/index.csv")[["image_id", "row"]]
    g = g.merge(idx, on="image_id", validate="one_to_one")

    feat = pd.read_csv(ROOT / "data/slide_features.csv", keep_default_na=False)[["image_id", "fg_frac", "ink_blue", "ink_green", "ink_black"]]
    feat["ink_max"] = feat[["ink_blue", "ink_green", "ink_black"]].max(axis=1)
    tis = pd.read_csv(ROOT / "data/cache/tissue_m2.csv")[["image_id", "n_info240_mode0"]]
    low = set(pd.read_csv(ROOT / "data/low_tissue.csv").image_id)
    noise = set(pd.read_csv(ROOT / "outputs/model2/noise_removed_final2_rad13_08_ka15_10.csv").image_id)
    f1 = pd.read_csv(ROOT / "outputs/model2/final1_oof.csv")[["image_id", "pred"]].rename(columns={"pred": "pred_final1"})
    c0 = pd.read_csv(ROOT / "outputs/ensemble/oof_avg.csv")[["image_id", "pred_C0"]]

    with Pool(args.workers, initializer=_init) as pool:
        mt = pd.DataFrame(pool.map(_metrics, list(zip(g.image_id, g.row)), chunksize=16))
    m = (g.merge(mt, on="image_id", validate="one_to_one").merge(feat[["image_id", "fg_frac", "ink_max"]], on="image_id", how="left")
          .merge(tis, on="image_id", how="left").merge(f1, on="image_id", how="left").merge(c0, on="image_id", how="left"))
    m["pen_suspect"] = m.ink_max >= rr.PEN_MIN
    m["low_tissue"] = m.image_id.isin(low)
    m["in_noise_list"] = m.image_id.isin(noise)
    thr = float(np.nanpercentile(m.loc[m.group == "control", "blur"], rr.BLUR_PCT))
    m["blur_low"] = m.blur < thr
    m = rr.label_columns(m)
    for k, col in (("final1", "pred_final1"), ("c0", "pred_C0")):
        e = m[col] - m.isup
        m[f"{k}_same_dir_2plus"] = np.where(m.group == "error", (e.abs() >= 2) & (np.sign(e) == np.sign(m.err)), np.nan)

    s = rr.draw_sample(m)
    OUT.mkdir(parents=True)
    (IMG / "blind").mkdir(parents=True)
    (IMG / "all_415").mkdir()
    m.drop(columns=["row"]).to_csv(OUT / "metrics.csv", index=False)
    s[["review_id", "image_id", "group", "direction", "isup", "gleason_score", "pred", "err", "in_noise_list", "mask"]].to_csv(
        OUT / "answer_key.csv", index=False)
    pd.DataFrame({"review_id": s.review_id, "tissue_amount": "", "pen": "", "blur": "", "label_suspect": "", "memo": ""}).to_csv(
        OUT / "ratings_template.csv", index=False)
    cc = rr.cell_counts(m)
    (OUT / "thresholds.json").write_text(json.dumps({
        "seed": rr.SEED, "n_per_cell": rr.N_PER_CELL, "n_ctrl_per_isup": rr.N_CTRL_PER_ISUP, "cells": cc.to_dict("records"),
        "control": "radboud, final_2 pred == isup", "n_error": int((m.group == "error").sum()), "n_control": int((m.group == "control").sum()),
        "blur_rule": f"median 3x3 Laplacian variance over tissue tiles (mean < {rr.TISSUE_MEAN}) of the Model 2 mode 0 mosaic",
        "blur_threshold": thr, "blur_pct_of_control": rr.BLUR_PCT, "pen_min": rr.PEN_MIN, "mask_min_frac": rr.MASK_MIN_FRAC},
        indent=1, ensure_ascii=False))
    jobs = [(r.image_id, r.row, r.review_id, IMG / "blind" / f"{r.review_id}.jpg") for r in s.itertuples()]
    e = m[m.group == "error"]
    jobs += [(r.image_id, r.row, r.image_id[:12], IMG / "all_415" / f"{r.image_id}.jpg") for r in e.itertuples()]
    with Pool(args.workers, initializer=_init) as pool:
        n = len(pool.map(_render, jobs, chunksize=4))
    print(cc.to_string(index=False))
    print(f"error {len(e)}, control {(m.group == 'control').sum()}, blur threshold {thr:.1f}, images {n}")


if __name__ == "__main__":
    main()
