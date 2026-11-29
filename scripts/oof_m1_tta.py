"""Re-predict Model 1 OOF with the original inference (mode 0 + mode 2 average, TTA 12), no retraining.

For each fold f the fold's epoch-20 weights predict every non-excluded slide of fold f (all 10,615 slides in total,
including the 440 noise-list slides), fp32. Existing OOF files are not touched; new files:
  <run-root>/oof_tta_all_10615.csv   image_id, fold, provider, isup, removed, probs_mode0, probs_mode2, probs_raw, pred
and, with --abc, outputs/model1_c1/qwk_abc_tta.csv (a/b/c table on these predictions).

Usage:
  uv run python scripts/oof_m1_tta.py --run-root outputs/model1 --n 100 --time-only   # speed check
  uv run python scripts/oof_m1_tta.py --run-root outputs/model1
  uv run python scripts/oof_m1_tta.py --run-root outputs/model1_c1 --abc
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from panda_repro.c1_eval import qwk_abc
from panda_repro.dataset import load_remove_ids, split_fold
from panda_repro.metrics import qwk
from panda_repro.tta_m1 import predict_mode, round_default
from panda_repro.train_lib import Model1Net

ROOT = Path(__file__).resolve().parents[1]
REMOVE = ROOT / "outputs" / "model2" / "noise_removed_model1_thresh16.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", required=True)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--n", type=int, default=None, help="with --time-only: slides of fold 0 to time")
    ap.add_argument("--time-only", action="store_true")
    ap.add_argument("--abc", action="store_true", help="also write outputs/model1_c1/qwk_abc_tta.csv")
    args = ap.parse_args()
    run_root = ROOT / args.run_root
    out = run_root / "oof_tta_all_10615.csv"
    if not args.time_only and out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    device = torch.device("cuda")
    removed = load_remove_ids(REMOVE)
    parts = []
    for f in range(5):
        _, va = split_fold(ROOT / "data" / "cache", f)
        if args.time_only:
            va = va.sample(args.n, random_state=0)
        model = Model1Net(pretrained=False).to(device)
        model.load_state_dict(torch.load(run_root / f"fold{f}_seed42_ep20" / "model_epoch20.pth", map_location=device))
        model.eval()
        t0 = time.perf_counter()
        p0 = predict_mode(model, ROOT, va, 0, device, args.batch)
        p2 = predict_mode(model, ROOT, va, 2, device, args.batch)
        sec = time.perf_counter() - t0
        if args.time_only:
            print(f"{len(va)} slides x 2 modes x 12 TTA: {sec:.1f}s = {sec / len(va):.3f} s/slide "
                  f"-> 10,615 slides ~ {sec / len(va) * 10615 / 60:.0f} min per model set", flush=True)
            return
        d = va[["image_id", "fold", "provider", "isup"]].assign(
            removed=va.image_id.isin(removed), probs_mode0=p0, probs_mode2=p2, probs_raw=(p0 + p2) / 2)
        d["pred"] = round_default(d.probs_raw)
        parts.append(d)
        print(f"fold {f}: {len(d)} slides {sec:.0f}s qwk {qwk(d.isup, d.pred, 6):.4f}", flush=True)
    oof = pd.concat(parts, ignore_index=True)
    assert oof.image_id.is_unique and len(oof) == 10615
    oof.to_csv(out, index=False)
    print(f"-> {out}, qwk all {qwk(oof.isup, oof.pred, 6):.4f}")
    if args.abc:
        abc_out = ROOT / "outputs" / "model1_c1" / "qwk_abc_tta.csv"
        if abc_out.exists():
            raise SystemExit(f"refusing to overwrite {abc_out}")
        c0 = pd.read_csv(ROOT / "outputs" / "model1" / "oof_tta_all_10615.csv")
        c1 = pd.read_csv(ROOT / "outputs" / "model1_c1" / "oof_tta_all_10615.csv")
        tab = qwk_abc(c1, c0, removed)
        tab.to_csv(abc_out, index=False)
        print(tab.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
