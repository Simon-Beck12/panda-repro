"""Local check of src/panda_repro/kaggle_infer.py on 100 training slides (no upload, no training).

1. tiles : mosaics made fresh from the TIFFs vs the training caches / PNGs (pixel difference)
2. values: every fold model (C0, C1, final_2; 15 models) on the 100 slides; the value of the fold model that did not
           train on the slide vs the existing OOF (mode 0 and mode 2, 12 TTA views)
3. CLI   : submission (a) in two shards and (b) in one run, combined to submission.csv; raw values vs step 2
Pass rules, fixed before running: pixel difference 0; |value - OOF| <= 1e-3 for every slide, model set and mode;
no grade change against the OOF.

Outputs (refuse to overwrite), outputs/kaggle_check/: sample.csv, tiles.csv, values.csv, raw_all.csv, cli_*.csv,
summary.json. Weight links with the dataset file names: data/kaggle_weights/ (symlinks, gitignored).
Usage: uv run python scripts/verify_kaggle_infer.py [--n 100]
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from panda_repro import kaggle_infer as k
from panda_repro.cache import open_cache, read_png_rgb
from panda_repro.tiles_m2 import open_cache as open_cache_m2

ROOT = Path(__file__).resolve().parents[1]
OUT, WDIR = ROOT / "outputs" / "kaggle_check", ROOT / "data" / "kaggle_weights"
IMAGES = ROOT / "data" / "train_images"
TOL = 1e-3
OOF = {"c0": "model1/oof_tta_all_10615.csv", "c1": "model1_c1/oof_tta_all_10615.csv", "f2": "model2_final2/final2_oof.csv"}
SRC = {"c0": "model1/fold{f}_seed42_ep20/model_epoch20.pth", "c1": "model1_c1/fold{f}_seed42_ep20/model_epoch20.pth",
       "f2": "model2_final2/final2_fold{f}_seed1222_ep30/model_latest.pth"}


def sample_rows(n: int) -> pd.DataFrame:
    """Spread over provider x ISUP (seed 42), excluded slide left out; keeps row (cache row) and fold."""
    idx = pd.read_csv(ROOT / "data/cache/index.csv")
    idx = idx[~idx.excluded]
    cells = [g for _, g in idx.groupby(["provider", "isup"])]
    base, rest = divmod(n, len(cells))
    parts = [g.sample(base + (i < rest), random_state=42 + i) for i, g in enumerate(cells)]
    return pd.concat(parts).sort_values("image_id").reset_index(drop=True)


def link_weights():
    WDIR.mkdir(parents=True, exist_ok=True)
    for s, fmt in SRC.items():
        for f in range(5):
            p = WDIR / f"{s}_fold{f}.pth"
            if not p.exists():
                p.symlink_to(ROOT / "outputs" / fmt.format(f=f))


def check_tiles(rows) -> pd.DataFrame:
    m1c, m2c = open_cache(ROOT / "data/cache", 0), {m: open_cache_m2(ROOT / "data/cache", m) for m in k.MODES}
    rec = []
    for r in rows.itertuples():
        img = k.read_level1(IMAGES / f"{r.image_id}.tiff")
        ref = {"m1_mode0": m1c[r.row], "m1_mode2": read_png_rgb(ROOT / f"data/tiles/mode2/{r.image_id}.png"),
               "m2_mode0": m2c[0][r.row], "m2_mode2": m2c[2][r.row]}
        new = {f"m{i}_mode{m}": fn(img, m) for i, fn in ((1, k.mosaic_m1), (2, k.mosaic_m2)) for m in k.MODES}
        rec.append({"image_id": r.image_id} | {c: int(np.abs(new[c].astype(int) - ref[c].astype(int)).max()) for c in ref})
    return pd.DataFrame(rec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    args = ap.parse_args()
    if OUT.exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    OUT.mkdir(parents=True)
    link_weights()
    rows = sample_rows(args.n)
    rows.to_csv(OUT / "sample.csv", index=False)
    tiles = check_tiles(rows)
    tiles.to_csv(OUT / "tiles.csv", index=False)
    summ = {"n": len(rows), "tiles_max_diff": {c: int(tiles[c].max()) for c in tiles.columns[1:]}}
    print(json.dumps(summ), flush=True)

    models = {f"{s}_f{f}": ("m2" if s == "f2" else "m1", WDIR / f"{s}_fold{f}.pth") for s in SRC for f in range(5)}
    t0 = time.perf_counter()
    raw = k.predict(list(rows.image_id), IMAGES, models)
    summ["all15_seconds"] = round(time.perf_counter() - t0, 1)
    k.write_csv(OUT / "raw_all.csv", raw)
    torch.cuda.empty_cache()

    rec = []
    for s, p in OOF.items():
        oof = pd.read_csv(ROOT / "outputs" / p).set_index("image_id").loc[rows.image_id]
        assert (oof.fold.values == rows.fold.values).all() and (oof.isup.values == rows.isup.values).all()
        new = {m: np.array([raw[f"{s}_f{f}_m{m}"][i] for i, f in enumerate(rows.fold)]) for m in k.MODES}
        d = pd.DataFrame({"image_id": rows.image_id, "fold": rows.fold, "provider": rows.provider, "isup": rows.isup,
                          "set": s, "new_m0": new[0], "new_m2": new[2], "oof_m0": oof.probs_mode0.values,
                          "oof_m2": oof.probs_mode2.values, "oof_raw": oof.probs_raw.values, "oof_pred": oof.pred.values})
        d["new_raw"] = (d.new_m0.astype(float) + d.new_m2.astype(float)) / 2
        d["new_pred"] = (d.new_raw.values[:, None] >= np.array([0.5, 1.5, 2.5, 3.5, 4.5])).sum(1)
        rec.append(d)
    v = pd.concat(rec, ignore_index=True)
    v.to_csv(OUT / "values.csv", index=False)
    summ["values"] = {s: {"max_abs_diff_m0": float((d.new_m0 - d.oof_m0).abs().max()),
                          "max_abs_diff_m2": float((d.new_m2 - d.oof_m2).abs().max()),
                          "n_grade_changed": int((d.new_pred != d.oof_pred).sum())} for s, d in v.groupby("set")}

    summ["cli"] = {}
    for m1, shards in (("c1", ["0/2", "1/2"]), ("c0", ["0/1"])):
        files, sec = [], 0.0
        for sh in shards:
            f = OUT / f"cli_raw_{m1}_{sh.replace('/', 'of')}.csv"
            t0 = time.perf_counter()
            subprocess.run([sys.executable, k.__file__, "--m1", m1, "--ids", str(OUT / "sample.csv"), "--images", str(IMAGES),
                            "--weights", str(WDIR), "--out", str(f), "--shard", sh], check=True)
            sec += time.perf_counter() - t0
            files.append(str(f))
        sub = OUT / f"cli_submission_{m1}.csv"
        subprocess.run([sys.executable, k.__file__, "--m1", m1, "--combine", *files, "--submission", str(sub)], check=True)
        got = k.read_csv(files)
        order = np.argsort(got["image_id"])
        ref = np.argsort(raw["image_id"])
        diff = max(float(np.abs(np.array(got[c])[order] - np.array(raw[c], float)[ref]).max()) for c in got if c != "image_id")
        exp = k.combine(raw, m1)
        s = pd.read_csv(sub).set_index("image_id").isup_grade
        summ["cli"][m1] = {"seconds": round(sec, 1), "shards": len(shards), "max_abs_diff_vs_step2": diff,
                           "n_rows": len(s), "n_grade_diff_vs_step2": int((s.loc[exp["image_id"]].values != exp["isup_grade"]).sum())}
    summ["passed"] = bool(all(x == 0 for x in summ["tiles_max_diff"].values())
                          and all(x["n_grade_changed"] == 0 and x["max_abs_diff_m0"] <= TOL and x["max_abs_diff_m2"] <= TOL
                                  for x in summ["values"].values())
                          and all(x["max_abs_diff_vs_step2"] <= TOL and x["n_grade_diff_vs_step2"] == 0
                                  for x in summ["cli"].values()))
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
