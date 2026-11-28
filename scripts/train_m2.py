"""Train Model 2 final_1 (B1, noise-removal model) on one fold. Settings: src/configs/final_1.yaml
(see docs/model2_train_config.md). Only fold, seed and the number of epochs to run are arguments; the lr
schedule is always the 30-epoch one.

Outputs (refuses to overwrite): outputs/model2/final1_fold{F}_seed{S}_ep{E}/
  config.json, log.csv (per epoch), oof.csv (validation logits of the last epoch, mode 0, no TTA),
  gpu.csv, train.log, model_latest.pth (weights of the last epoch; gitignored)

Usage: uv run python scripts/train_m2.py --fold 0 --epochs 1
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from panda_repro.dataset import worker_init
from panda_repro.dataset_m2 import M2Dataset, final1_transform, load_rows, split_fold
from panda_repro.train_m2_lib import (CFG_FINAL1, GpuSampler, Model2Net, isup_from_logits, lr_at_epoch,
                                      train_epoch, val_epoch, val_metrics)

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--seed", type=int, default=CFG_FINAL1["seed"])
    ap.add_argument("--epochs", type=int, default=CFG_FINAL1["n_epochs"], help="epochs to run (original: 30)")
    ap.add_argument("--num-workers", type=int, default=CFG_FINAL1["num_workers"])
    args = ap.parse_args()
    cfg = CFG_FINAL1

    out = ROOT / "outputs" / "model2" / f"final1_fold{args.fold}_seed{args.seed}_ep{args.epochs}"
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    out.mkdir(parents=True)
    logf = open(out / "train.log", "w")

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n"); logf.flush()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True  # original: seed_torch + Trainer(deterministic=True)
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda")
    cache = ROOT / "data" / "cache"
    rows = load_rows(cache, ROOT / "data" / "train.csv")
    tr, va = split_fold(rows, args.fold)
    meta = cfg | {"fold": args.fold, "seed": args.seed, "epochs_run": args.epochs, "num_workers": args.num_workers,
                  "n_train": len(tr), "n_valid": len(va), "labels": "train.csv (original labels)",
                  "augment": "final_1 (substitute A: alpha_affine / shift_limit dropped)",
                  "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0)}
    (out / "config.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    log(f"final_1 fold {args.fold} seed {args.seed}: train {len(tr)} / valid {len(va)} -> {out}")

    ds_tr = M2Dataset(cache, tr, transform=final1_transform(), mode_aug=True)
    ds_va = M2Dataset(cache, va, fixed_mode=0)
    dl_tr = DataLoader(ds_tr, batch_size=cfg["batch_size"], shuffle=True, num_workers=args.num_workers,
                       worker_init_fn=worker_init, pin_memory=True, drop_last=True)
    dl_va = DataLoader(ds_va, batch_size=cfg["batch_size"], shuffle=False, num_workers=args.num_workers,
                       worker_init_fn=worker_init, pin_memory=True)

    model = Model2Net(pretrained=True).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr_at_epoch(1), amsgrad=False)
    scaler = torch.amp.GradScaler("cuda")
    gpu = GpuSampler().start()
    hist = []
    try:
        for epoch in range(1, args.epochs + 1):
            lr = lr_at_epoch(epoch)
            for g in optimizer.param_groups:
                g["lr"] = lr
            torch.cuda.reset_peak_memory_stats()
            n0 = len(gpu.samples)
            tr_loss, n_img, tr_s, tr_wait = train_epoch(model, dl_tr, optimizer, scaler, criterion, device,
                                                        grad_acc=cfg["grad_acc"], log=log)
            va_loss, va_loss5, logits, va_s, va_wait = val_epoch(model, dl_va, criterion, device)
            met = val_metrics(va, logits)
            util = [u for _, u, _ in gpu.samples[n0:]]
            mem = [m for _, _, m in gpu.samples[n0:]]
            row = {"epoch": epoch, "lr": lr, "train_loss": tr_loss, "val_loss": va_loss, "val_loss5": va_loss5,
                   **met, "train_s": round(tr_s, 1), "val_s": round(va_s, 1), "epoch_s": round(tr_s + va_s, 1),
                   "train_img_per_s": round(n_img / tr_s, 1), "gpu_img_per_s": round(n_img / (tr_s - tr_wait), 1),
                   "data_wait_s": round(tr_wait, 1), "data_wait_pct": round(100 * tr_wait / tr_s, 1),
                   "val_data_wait_pct": round(100 * va_wait / va_s, 1),
                   "gpu_util_mean": round(float(np.mean(util)), 1) if util else float("nan"),
                   "gpu_mem_max_mb": max(mem) if mem else float("nan"),
                   "max_alloc_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
            hist.append(row)
            pd.DataFrame(hist).to_csv(out / "log.csv", index=False)
            log(" ".join(f"{k} {v:.5g}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()))
            raw, pred = isup_from_logits(logits)
            oof = va[["image_id", "fold", "provider", "isup", "gleason_score"]].assign(pred_raw=raw, pred=pred, epoch=epoch)
            for j in range(logits.shape[1]):
                oof[f"logit_{j}"] = logits[:, j]
            oof.to_csv(out / "oof.csv", index=False)
        torch.save(model.state_dict(), out / "model_latest.pth")
    finally:
        pd.DataFrame(gpu.stop(), columns=["t_s", "util_pct", "mem_mb"]).to_csv(out / "gpu.csv", index=False)
        logf.close()


if __name__ == "__main__":
    main()
