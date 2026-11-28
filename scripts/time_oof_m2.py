"""Time the final_1 OOF prediction (kernel.py local mode) on N validation slides.

Per slide: mode 0 and mode 2 mosaics, each with 12 TTA views (hflip x vflip x rot90 0/90/180), logits averaged
over views, ISUP value = sum of sigmoid(first 5); the two modes are averaged. The original ran this in fp32
(no autocast in kernel.py); fp32 is timed, and AMP fp16 is timed too for reference.

Output: outputs/model2/oof_timing.csv and oof_timing_preds.csv (refuse to overwrite)
Usage: uv run python scripts/time_oof_m2.py --weights outputs/model2/final1_fold0_seed1222_ep1/model_latest.pth --n 100
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from panda_repro.dataset_m2 import M2Dataset, load_rows, prepare_batch, split_fold
from panda_repro.train_m2_lib import Model2Net, predict_tta

ROOT = Path(__file__).resolve().parents[1]


def run(model, rows, amp, batch, device):
    cache = ROOT / "data" / "cache"
    raws = []
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for mode in (0, 2):
        dl = DataLoader(M2Dataset(cache, rows, fixed_mode=mode), batch_size=batch, num_workers=4, pin_memory=True)
        r = []
        for b in dl:
            x, _ = prepare_batch(b, device)
            logits = predict_tta(model, x, amp=amp)
            r.append(torch.sigmoid(logits[:, :5]).sum(1).float().cpu().numpy())
        raws.append(np.concatenate(r))
    torch.cuda.synchronize()
    return (raws[0] + raws[1]) / 2, raws, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--batch", type=int, default=2, help="original kernel.py batch size 2")
    args = ap.parse_args()
    out_dir = ROOT / "outputs" / "model2"
    outs = [out_dir / "oof_timing.csv", out_dir / "oof_timing_preds.csv"]
    for p in outs:
        if p.exists():
            raise SystemExit(f"refusing to overwrite {p}")
    device = torch.device("cuda")
    rows = load_rows(ROOT / "data" / "cache", ROOT / "data" / "train.csv")
    _, va = split_fold(rows, args.fold)
    va = va.sample(args.n, random_state=0).reset_index(drop=True)
    model = Model2Net(pretrained=False).to(device)
    model.load_state_dict(torch.load(ROOT / args.weights, map_location=device))
    model.eval()
    run(model, va.head(4), False, args.batch, device)  # warm-up (cudnn, workers)
    res, preds = [], va[["image_id", "isup"]].copy()
    for name, amp in (("fp32", False), ("amp_fp16", True)):
        raw, (r0, r2), sec = run(model, va, amp, args.batch, device)
        res.append({"precision": name, "slides": len(va), "forward_passes": len(va) * 24, "batch": args.batch,
                    "seconds": round(sec, 2), "s_per_slide": round(sec / len(va), 4),
                    "est_10615_min": round(sec / len(va) * 10615 / 60, 1)})
        preds[f"probs_raw_{name}"], preds[f"mode0_{name}"], preds[f"mode2_{name}"] = raw, r0, r2
        print(res[-1], flush=True)
    pd.DataFrame(res).to_csv(outs[0], index=False)
    preds.to_csv(outs[1], index=False)
    print("max |fp32 - amp| on probs_raw:", float(np.abs(preds.probs_raw_fp32 - preds.probs_raw_amp_fp16).max()))


if __name__ == "__main__":
    main()
