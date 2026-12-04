"""OOF prediction of the final_2 + segmentation auxiliary runs, exactly as scripts/oof_m2.py does for final_2.

Per validation slide of fold f: mode 0 and mode 2 mosaics, 12 TTA views each, logits of the classification output
averaged over the views, value = sum of sigmoid(first 5 logits); probs_raw = mean of the two modes; fp32, batch 2.
Only the model class differs (Model2SegNet, called without a center, so the segmentation heads are not used).
All non-excluded slides of the fold are predicted, including slides the noise list removed from training and validation.

Output (refuses to overwrite): --out (default outputs/model2_seg/seg_oof.csv)
  image_id, fold, provider, isup, gleason_score, probs_mode0, probs_mode2, probs_raw, pred
Usage: uv run python scripts/oof_m2seg.py
"""

import argparse
import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from panda_repro.dataset_m2 import load_rows, split_fold
from panda_repro.metrics import qwk
from panda_repro.train_m2seg_lib import Model2SegNet

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("oof_m2", ROOT / "scripts" / "oof_m2.py")
_oof_m2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_oof_m2)
predict_mode = _oof_m2.predict_mode          # the final_2 OOF routine, unchanged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--run-fmt", default="outputs/model2_seg/seg_fold{f}_seed1222_ep30")
    ap.add_argument("--out", default="outputs/model2_seg/seg_oof.csv")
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
        model = Model2SegNet(pretrained=False).to(device)
        model.load_state_dict(torch.load(ROOT / args.run_fmt.format(f=f) / "model_latest.pth", map_location=device))
        model.eval()
        p0 = predict_mode(model, va, 0, args.batch, device)
        p2 = predict_mode(model, va, 2, args.batch, device)
        d = va[["image_id", "fold", "provider", "isup", "gleason_score"]].assign(
            probs_mode0=p0, probs_mode2=p2, probs_raw=(p0 + p2) / 2)
        d["pred"] = (d.probs_raw.values[:, None] >= np.array([0.5, 1.5, 2.5, 3.5, 4.5])).sum(1)
        parts.append(d)
        print(f"fold {f}: {len(d)} slides, {time.perf_counter() - t0:.0f}s, qwk {qwk(d.isup, d.pred, 6):.4f}", flush=True)
    oof = pd.concat(parts, ignore_index=True)
    assert oof.image_id.is_unique
    oof.to_csv(out, index=False)
    print(f"-> {out} ({len(oof)} rows), overall qwk {qwk(oof.isup, oof.pred, 6):.4f}")


if __name__ == "__main__":
    main()
