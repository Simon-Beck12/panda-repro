"""Train Model 1 (EfficientNet-B0, 36 x 256 tiles, ordinal BCE) on one fold.

Settings follow the original Model 1 (docs/model1_train_config.md); only fold, seed and the
number of epochs to run are arguments. The lr schedule is always the 30-epoch one.

Optional (C1): --remove-list <csv with image_id> drops those slides from train and valid (original noise
removal); --out-root sets the output root (default outputs/model1). Defaults reproduce the C0 runs exactly.

Optional logging: --wandb sends per-epoch metrics and the config to Weights & Biases (default off; local files in
data/wandb/, gitignored; the API key comes from the user's own wandb login and is never stored in the repo).
--max-steps N (testing only) keeps the first N batches of train and valid rows.

Outputs (refuses to overwrite): <out-root>/fold{F}_seed{S}_ep{E}/
  config.json   settings and environment
  log.csv       one row per epoch: lr, losses, acc, qwk (all / karolinska / radboud), times,
                data-wait share (time blocked on the DataLoader), GPU img/s excluding wait, GPU use
  oof.csv       validation predictions of the last epoch (image_id, isup, pred_raw, pred, logit_0..4)
  gpu.csv       GPU utilization / memory sampled every second
  train.log     text log
  model_epoch{N}.pth  weights at the save epoch (20) and at the last epoch (gitignored)

Usage: uv run python scripts/train.py --fold 0 --seed 42 --epochs 1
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

from panda_repro.dataset import (MIXUP_P, MosaicDataset, collate_mix, load_remove_ids, split_fold,
                                 train_transform, worker_init)
from panda_repro.train_lib import (CFG, GpuSampler, Model1Net, lr_at_epoch, preds_from_logits,
                                   train_epoch, val_epoch, val_metrics)

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--seed", type=int, default=CFG["seed"])
    ap.add_argument("--epochs", type=int, default=CFG["save_epoch"], help="epochs to run (original: 20)")
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--num-workers", type=int, default=CFG["num_workers"])
    ap.add_argument("--remove-list", default=None, help="csv with image_id column: slides dropped from train and valid")
    ap.add_argument("--out-root", default="outputs/model1")
    ap.add_argument("--wandb", action="store_true", help="log to Weights & Biases (default off)")
    ap.add_argument("--wandb-project", default="panda-repro")
    ap.add_argument("--max-steps", type=int, default=None, help="testing only: limit train/valid to N batches")
    args = ap.parse_args()

    out = ROOT / args.out_root / f"fold{args.fold}_seed{args.seed}_ep{args.epochs}"
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    out.mkdir(parents=True)
    logf = open(out / "train.log", "w")

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n"); logf.flush()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda")
    cache = ROOT / args.cache
    drop = load_remove_ids(ROOT / args.remove_list if args.remove_list else None)
    tr, va = split_fold(cache, args.fold, drop)
    if args.max_steps:
        tr, va = tr.head(args.max_steps * CFG["batch_size"]), va.head(args.max_steps * CFG["batch_size"])
    cfg = CFG | {"fold": args.fold, "seed": args.seed, "epochs_run": args.epochs, "cache": args.cache,
                 "num_workers": args.num_workers, "n_train": len(tr), "n_valid": len(va),
                 "labels": f"train.csv minus {len(drop)} slides in {args.remove_list}" if drop else "train.csv (not denoised)",
                 "remove_list": args.remove_list, "n_removed_total": len(drop), "torch": torch.__version__,
                 "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
                 "max_steps": args.max_steps, "wandb": args.wandb}
    (out / "config.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False))
    log(f"fold {args.fold} seed {args.seed}: train {len(tr)} / valid {len(va)} -> {out}")
    wb = None
    if args.wandb:
        import wandb
        wb_dir = ROOT / "data" / "wandb"
        wb_dir.mkdir(parents=True, exist_ok=True)
        wb = wandb.init(project=args.wandb_project, dir=str(wb_dir), config=cfg, job_type="train",
                        group=Path(args.out_root).name, name=f"{Path(args.out_root).name}/{out.name}")
        log(f"wandb run: {wb.name} ({wb.url})")

    ds_tr = MosaicDataset(cache, tr, transform=train_transform(), mixup_p=MIXUP_P)
    ds_va = MosaicDataset(cache, va)
    bs = CFG["batch_size"]
    dl_tr = DataLoader(ds_tr, batch_size=bs, shuffle=True, num_workers=args.num_workers,
                       worker_init_fn=worker_init, pin_memory=True, drop_last=False, collate_fn=collate_mix)
    dl_va = DataLoader(ds_va, batch_size=bs, shuffle=False, num_workers=args.num_workers,
                       worker_init_fn=worker_init, pin_memory=True, collate_fn=collate_mix)

    model = Model1Net(pretrained=True).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr_at_epoch(1))
    gpu = GpuSampler().start()
    rows = []
    try:
        for epoch in range(1, args.epochs + 1):
            lr = lr_at_epoch(epoch)
            for g in optimizer.param_groups:
                g["lr"] = lr
            n_gpu0 = len(gpu.samples)
            tr_loss, n_img, tr_s, tr_wait = train_epoch(model, dl_tr, optimizer, criterion, device, log=log)
            va_loss, logits, va_s, va_wait = val_epoch(model, dl_va, criterion, device)
            met = val_metrics(va, logits)
            util = [u for _, u, _ in gpu.samples[n_gpu0:]]
            mem = [m for _, _, m in gpu.samples[n_gpu0:]]
            row = {"epoch": epoch, "lr": lr, "train_loss": tr_loss, "val_loss": va_loss, **met,
                   "train_s": round(tr_s, 1), "val_s": round(va_s, 1), "epoch_s": round(tr_s + va_s, 1),
                   "train_img_per_s": round(n_img / tr_s, 1),
                   "gpu_img_per_s": round(n_img / (tr_s - tr_wait), 1),
                   "data_wait_s": round(tr_wait, 1), "data_wait_pct": round(100 * tr_wait / tr_s, 1),
                   "val_data_wait_pct": round(100 * va_wait / va_s, 1),
                   "gpu_util_mean": round(float(np.mean(util)), 1) if util else float("nan"),
                   "gpu_mem_max_mb": max(mem) if mem else float("nan"),
                   "max_alloc_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
            rows.append(row)
            pd.DataFrame(rows).to_csv(out / "log.csv", index=False)
            if wb is not None:
                wb.log(row, step=epoch)
            log(" ".join(f"{k} {v:.5g}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()))

            raw, pred = preds_from_logits(logits)
            oof = va[["image_id", "fold", "provider", "isup"]].assign(pred_raw=raw, pred=pred, epoch=epoch)
            for j in range(logits.shape[1]):
                oof[f"logit_{j}"] = logits[:, j]
            oof.to_csv(out / "oof.csv", index=False)
            if epoch == CFG["save_epoch"] or epoch == args.epochs:
                torch.save(model.state_dict(), out / f"model_epoch{epoch}.pth")
    finally:
        pd.DataFrame(gpu.stop(), columns=["t_s", "util_pct", "mem_mb"]).to_csv(out / "gpu.csv", index=False)
        if wb is not None:
            wb.finish()
        logf.close()


if __name__ == "__main__":
    main()
