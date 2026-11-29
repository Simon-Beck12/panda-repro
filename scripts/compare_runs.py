"""Compare two finished Model 2 runs that should be identical (same seed and settings).

Checks: log.csv metrics (timing / GPU columns ignored), oof.csv (all columns), model_latest.pth (every tensor),
config.json. Writes a JSON summary (refuses to overwrite).
Usage: uv run python scripts/compare_runs.py --a <run dir> --b <run dir> --out outputs/model2/f2_repro_check.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
METRICS = ["epoch", "lr", "train_loss", "val_loss", "val_loss5", "acc", "qwk", "qwk_k", "qwk_r"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = ROOT / args.out
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    a, b = ROOT / args.a, ROOT / args.b
    la, lb = pd.read_csv(a / "log.csv"), pd.read_csv(b / "log.csv")
    oa, ob = pd.read_csv(a / "oof.csv"), pd.read_csv(b / "oof.csv")
    logit = [c for c in oa.columns if c.startswith("logit_")]
    wa = torch.load(a / "model_latest.pth", map_location="cpu")
    wb = torch.load(b / "model_latest.pth", map_location="cpu")
    diff = {k: float((wa[k].double() - wb[k].double()).abs().max()) for k in wa}
    res = {"a": args.a, "b": args.b,
           "config_equal": (a / "config.json").read_text() == (b / "config.json").read_text(),
           "metrics_a": la[METRICS].iloc[-1].to_dict(), "metrics_b": lb[METRICS].iloc[-1].to_dict(),
           "metrics_equal": bool(la[METRICS].equals(lb[METRICS])),
           "oof_rows": len(oa), "oof_equal": bool(oa.equals(ob)),
           "max_abs_logit_diff": float(np.abs(oa[logit].values - ob[logit].values).max()),
           "n_pred_changed": int((oa.pred != ob.pred).sum()),
           "n_tensors": len(wa), "n_tensors_different": int(sum(v > 0 for v in diff.values())),
           "max_abs_weight_diff": max(diff.values()),
           "epoch_s": [float(la.epoch_s.iloc[-1]), float(lb.epoch_s.iloc[-1])],
           "train_img_per_s": [float(la.train_img_per_s.iloc[-1]), float(lb.train_img_per_s.iloc[-1])],
           "data_wait_pct": [float(la.data_wait_pct.iloc[-1]), float(lb.data_wait_pct.iloc[-1])],
           "gpu_mem_max_mb": [float(la.gpu_mem_max_mb.iloc[-1]), float(lb.gpu_mem_max_mb.iloc[-1])]}
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
