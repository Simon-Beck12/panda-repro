"""final_1 OOF prediction (original kernel.py local mode) with each fold's latest weights, fp32.

Per validation slide of fold f: mode 0 and mode 2 mosaics, 12 TTA views each (hflip x vflip x rot90 0/90/180),
logits averaged over the views, value = sum of sigmoid(first 5 logits); probs_raw = mean of the two modes.

Output (refuses to overwrite): --out (default outputs/model2/final1_oof.csv). All non-excluded slides of the fold are
predicted, including slides that a noise list removed from that run's validation set.
  image_id, fold, provider, isup, gleason_score, probs_raw, probs_mode0, probs_mode2, pred (rounded probs_raw)
Usage: uv run python scripts/oof_m2.py
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from panda_repro.dataset_m2 import M2Dataset, load_rows, prepare_batch, split_fold
from panda_repro.metrics import qwk
from panda_repro.train_m2_lib import Model2Net, predict_tta

ROOT = Path(__file__).resolve().parents[1]


def predict_mode(model, rows, mode, batch, device):
    dl = DataLoader(M2Dataset(ROOT / "data" / "cache", rows, fixed_mode=mode), batch_size=batch,
                    num_workers=4, pin_memory=True)
    out = []
    for b in dl:
        x, _ = prepare_batch(b, device)
        out.append(torch.sigmoid(predict_tta(model, x, amp=False)[:, :5]).sum(1).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--batch", type=int, default=2, help="original kernel.py batch size")
    ap.add_argument("--run-fmt", default="outputs/model2/final1_fold{f}_seed1222_ep30")
    ap.add_argument("--out", default="outputs/model2/final1_oof.csv")
    args = ap.parse_args()
    out = ROOT / args.out
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    device = torch.device("cuda")
    rows = load_rows(ROOT / "data" / "cache", ROOT / "data" / "train.csv")
    parts = []
    for f in args.folds:
        t0 = time.perf_counter()
        _, va = split_fold(rows, f)
        model = Model2Net(pretrained=False).to(device)
        w = ROOT / args.run_fmt.format(f=f) / "model_latest.pth"
        model.load_state_dict(torch.load(w, map_location=device))
        model.eval()
        p0 = predict_mode(model, va, 0, args.batch, device)
        p2 = predict_mode(model, va, 2, args.batch, device)
        d = va[["image_id", "fold", "provider", "isup", "gleason_score"]].assign(
            probs_mode0=p0, probs_mode2=p2, probs_raw=(p0 + p2) / 2)
        # original MyOptimizedRounder.predict_default_thres: count of thresholds [0.5, ..., 4.5] <= value
        d["pred"] = (d.probs_raw.values[:, None] >= np.array([0.5, 1.5, 2.5, 3.5, 4.5])).sum(1)
        parts.append(d)
        print(f"fold {f}: {len(d)} slides, {time.perf_counter() - t0:.0f}s, "
              f"qwk(probs_raw rounded) {qwk(d.isup, d.pred, 6):.4f}", flush=True)
    oof = pd.concat(parts, ignore_index=True)
    assert oof.image_id.is_unique
    oof.to_csv(out, index=False)
    print(f"-> {out} ({len(oof)} rows), overall qwk {qwk(oof.isup, oof.pred, 6):.4f}")


if __name__ == "__main__":
    main()
