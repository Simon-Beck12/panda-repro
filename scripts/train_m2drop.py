"""Train final_2 (B1) with tile dropout (dataset_m2drop.DropF2Dataset) on one fold.

Same settings as the final_2 runs of scripts/train_m2.py --config final2 (seed 1222, final_2 noise list removed from
train and valid, 30-epoch schedule, batch 6, grad_acc 2, AMP fp16, cudnn deterministic, seeded 0.4.1-style augmentation
with Cutout, 4 workers, channels_last off, Model2Net, last-epoch weights). Only the tile dropout before the geometric
transform is added: --drop random (from the tissue tiles) or --drop cancer_free (only tissue tiles without
cancer pixels; slides without a usable mask fall back to random). No segmentation output.

Outputs (refuses to overwrite): outputs/model2_drop/drop_{kind}_fold{F}_seed{S}_ep{E}[_{tag}]/
  config.json (settings, git commit, uncommitted changes), log.csv (per epoch), oof.csv (validation logits of the last
  epoch, mode 0, no TTA), gpu.csv, train.log, model_latest.pth (gitignored)
Usage: uv run python scripts/train_m2drop.py --drop random --fold 0 --epochs 1 --tag a
"""

import argparse
import json
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from panda_repro.dataset import load_remove_ids, worker_init
from panda_repro.dataset_m2 import M2Dataset, load_rows, split_fold, worker_init_f2
from panda_repro.dataset_m2drop import KINDS, MAX_DROP, TISSUE_MEAN, DropF2Dataset, tile_cancer_path, tile_tissue_path
from panda_repro.train_m2_lib import (CFG_FINAL2, GpuSampler, Model2Net, isup_from_logits, lr_at_epoch, train_epoch,
                                      val_epoch, val_metrics)

ROOT = Path(__file__).resolve().parents[1]
REMOVE = "outputs/model2/noise_removed_final2_rad13_08_ka15_10.csv"


def git_info() -> dict:
    """Commit and whether the working tree differs from it. Called before the run directory is made. Untracked files
    under outputs/ (results of earlier runs, not code) are counted separately and do not set git_uncommitted_changes."""
    run = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout
    st = [l for l in run("status", "--porcelain", "--untracked-files=all").splitlines() if l.strip()]
    tracked = [l for l in st if not l.startswith("??")]
    untracked = [l[3:] for l in st if l.startswith("??")]
    code = [p for p in untracked if not p.startswith("outputs/")]
    return {"git_commit": run("rev-parse", "HEAD").strip(), "git_uncommitted_changes": bool(tracked or code),
            "git_n_modified_tracked": len(tracked), "git_n_untracked_code": len(code),
            "git_n_untracked_outputs": len(untracked) - len(code)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drop", choices=KINDS, required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--seed", type=int, default=CFG_FINAL2["seed"])
    ap.add_argument("--epochs", type=int, default=CFG_FINAL2["n_epochs"], help="epochs to run (schedule is always 30)")
    ap.add_argument("--num-workers", type=int, default=CFG_FINAL2["num_workers"])
    ap.add_argument("--remove-list", default=REMOVE)
    ap.add_argument("--out-root", default="outputs/model2_drop")
    ap.add_argument("--tag", default="", help="suffix of the run directory (e.g. a / b for the repeat check)")
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--wandb-project", default="panda-repro")
    ap.add_argument("--wandb-group", default=None, help="default model2_drop_{kind}")
    ap.add_argument("--max-steps", type=int, default=None, help="testing only: limit train/valid to N batches")
    args = ap.parse_args()
    cfg = CFG_FINAL2 | {"name": f"final_2_drop_{args.drop}", "tile_drop": args.drop, "tile_drop_max": MAX_DROP,
                        "tile_drop_rule": "k ~ uniform{0..16} per image; erased tiles = 0 after inversion (white), before the "
                                          "geometric transform; candidates = tissue tiles (random) or tissue tiles without "
                                          "cancer pixels in the level 1 mask (cancer_free); fewer if fewer candidates; "
                                          "no usable mask -> random",
                        "tile_tissue_rule": f"mask: >= 1 benign or cancer pixel in the level 1 unified mask (notebook 23); "
                                            f"no usable mask: raw RGB tile mean < {TISSUE_MEAN}",
                        "tile_drop_version": "v2 (tissue tiles only)"}
    group = args.wandb_group or f"model2_drop_{args.drop}"

    out = ROOT / args.out_root / (f"drop_{args.drop}_fold{args.fold}_seed{args.seed}_ep{args.epochs}" + (f"_{args.tag}" if args.tag else ""))
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    cache = ROOT / "data" / "cache"
    for m in (0, 2):
        for p, script in ((tile_cancer_path(cache, m), "build_tile_cancer.py"), (tile_tissue_path(cache, m), "build_tile_tissue.py")):
            if not p.exists():
                raise SystemExit(f"missing {p} (scripts/{script})")
    git = git_info()
    out.mkdir(parents=True)
    logf = open(out / "train.log", "w")

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n"); logf.flush()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda")
    rows = load_rows(cache, ROOT / "data" / "train.csv")
    drop = load_remove_ids(ROOT / args.remove_list if args.remove_list else None)
    if drop:
        rows = rows[~rows.image_id.isin(drop)].reset_index(drop=True)
    tr, va = split_fold(rows, args.fold)
    if args.max_steps:
        n = args.max_steps * cfg["batch_size"]
        tr, va = tr.head(n), va.head(n)
    tc = pd.read_csv(cache / "tile_cancer_status.csv").set_index("row").status
    meta = cfg | git | {
        "fold": args.fold, "seed": args.seed, "epochs_run": args.epochs, "num_workers": args.num_workers,
        "n_train": len(tr), "n_valid": len(va), "n_train_with_mask": int((tc.loc[tr.row] == "ok").sum()),
        "labels": f"train.csv minus {len(drop)} slides in {args.remove_list}" if drop else "train.csv (original labels)",
        "remove_list": args.remove_list, "n_removed_total": len(drop), "channels_last": False,
        "augment": "final_2 (0.4.1 brightness/contrast + Cutout on GPU, seeded) + tile dropout before the geometric transform",
        "max_steps": args.max_steps, "wandb": args.wandb, "tag": args.tag,
        "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0)}
    (out / "config.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    log(f"{cfg['name']} fold {args.fold} seed {args.seed}: train {len(tr)} ({meta['n_train_with_mask']} with mask) / valid {len(va)} -> {out}")
    log(f"git {meta['git_commit'][:7]} uncommitted changes: {meta['git_uncommitted_changes']} "
        f"(tracked {meta['git_n_modified_tracked']}, untracked code {meta['git_n_untracked_code']}, "
        f"untracked outputs {meta['git_n_untracked_outputs']})")

    ds_tr = DropF2Dataset(cache, tr, kind=args.drop, mode_aug=True)
    ds_va = M2Dataset(cache, va, fixed_mode=0)
    dl_tr = DataLoader(ds_tr, batch_size=cfg["batch_size"], shuffle=True, num_workers=args.num_workers,
                       worker_init_fn=worker_init_f2, pin_memory=True, drop_last=True)
    dl_va = DataLoader(ds_va, batch_size=cfg["batch_size"], shuffle=False, num_workers=args.num_workers,
                       worker_init_fn=worker_init, pin_memory=True)

    model = Model2Net(pretrained=True).to(device)
    wb = None
    if args.wandb:
        import wandb
        wb_dir = ROOT / "data" / "wandb"
        wb_dir.mkdir(parents=True, exist_ok=True)
        wb = wandb.init(project=args.wandb_project, dir=str(wb_dir), config=meta, job_type="train", group=group,
                        name=f"{group}/{out.name}")
        log(f"wandb run: {wb.name} ({wb.url})")
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr_at_epoch(1, cfg), amsgrad=False)
    scaler = torch.amp.GradScaler("cuda")
    gpu = GpuSampler().start()
    hist = []
    try:
        for epoch in range(1, args.epochs + 1):
            lr = lr_at_epoch(epoch, cfg)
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
            if wb is not None:
                wb.log(row, step=epoch)
            log(" ".join(f"{k} {v:.5g}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()))
            raw, pred = isup_from_logits(logits)
            oof = va[["image_id", "fold", "provider", "isup", "gleason_score"]].assign(pred_raw=raw, pred=pred, epoch=epoch)
            for j in range(logits.shape[1]):
                oof[f"logit_{j}"] = logits[:, j]
            oof.to_csv(out / "oof.csv", index=False)
        torch.save(model.state_dict(), out / "model_latest.pth")
    finally:
        pd.DataFrame(gpu.stop(), columns=["t_s", "util_pct", "mem_mb"]).to_csv(out / "gpu.csv", index=False)
        if wb is not None:
            wb.finish()
        logf.close()


if __name__ == "__main__":
    main()
