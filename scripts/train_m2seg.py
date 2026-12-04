"""Train final_2 (B1) with the 48 x 48 segmentation auxiliary output on one fold (train_m2seg_lib.py).

Same settings as the final_2 runs of scripts/train_m2.py --config final2 (seed 1222, final_2 noise list removed from
train and valid, 30-epoch schedule, batch 6, grad_acc 2, AMP fp16, cudnn deterministic, seeded 0.4.1-style augmentation,
4 workers, channels_last off); only the auxiliary head and loss are added. Validation uses the classification output.

Outputs (refuses to overwrite): outputs/model2_seg/seg_fold{F}_seed{S}_ep{E}[_{tag}]/
  config.json (settings, git commit, uncommitted changes), log.csv (per epoch), oof.csv (validation logits of the last
  epoch, mode 0, no TTA), gpu.csv, train.log, model_latest.pth (gitignored)
Usage: uv run python scripts/train_m2seg.py --fold 0 --epochs 1 --tag a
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
from panda_repro.dataset_m2seg import SegF2Dataset, mask48_path
from panda_repro.train_m2_lib import GpuSampler, isup_from_logits, lr_at_epoch, val_epoch, val_metrics
from panda_repro.train_m2seg_lib import CFG_SEG, Model2SegNet, train_epoch_seg

ROOT = Path(__file__).resolve().parents[1]
REMOVE = "outputs/model2/noise_removed_final2_rad13_08_ka15_10.csv"


def git_info() -> dict:
    run = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout
    st = [l for l in run("status", "--porcelain").splitlines() if l.strip()]
    return {"git_commit": run("rev-parse", "HEAD").strip(), "git_uncommitted_changes": bool(st),
            "git_n_modified_tracked": sum(not l.startswith("??") for l in st), "git_n_untracked": sum(l.startswith("??") for l in st)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--seed", type=int, default=CFG_SEG["seed"])
    ap.add_argument("--epochs", type=int, default=CFG_SEG["n_epochs"], help="epochs to run (schedule is always 30)")
    ap.add_argument("--num-workers", type=int, default=CFG_SEG["num_workers"])
    ap.add_argument("--remove-list", default=REMOVE)
    ap.add_argument("--out-root", default="outputs/model2_seg")
    ap.add_argument("--tag", default="", help="suffix of the run directory (e.g. a / b for the repeat check)")
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--wandb-project", default="panda-repro")
    ap.add_argument("--wandb-group", default="model2_seg")
    ap.add_argument("--max-steps", type=int, default=None, help="testing only: limit train/valid to N batches")
    args = ap.parse_args()
    cfg = CFG_SEG

    out = ROOT / args.out_root / (f"seg_fold{args.fold}_seed{args.seed}_ep{args.epochs}" + (f"_{args.tag}" if args.tag else ""))
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    cache = ROOT / "data" / "cache"
    for m in (0, 2):
        if not mask48_path(cache, m).exists():
            raise SystemExit(f"missing {mask48_path(cache, m)} (scripts/build_mask48.py)")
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
    m48 = pd.read_csv(cache / "mask48_status.csv").set_index("row").status
    meta = cfg | git_info() | {
        "fold": args.fold, "seed": args.seed, "epochs_run": args.epochs, "num_workers": args.num_workers,
        "n_train": len(tr), "n_valid": len(va), "n_train_with_mask": int((m48.loc[tr.row] == "ok").sum()),
        "labels": f"train.csv minus {len(drop)} slides in {args.remove_list}" if drop else "train.csv (original labels)",
        "remove_list": args.remove_list, "n_removed_total": len(drop), "channels_last": False,
        "augment": "final_2 (0.4.1 brightness/contrast + Cutout on GPU, seeded); geometric transform also on the target",
        "max_steps": args.max_steps, "wandb": args.wandb, "tag": args.tag,
        "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0)}
    (out / "config.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    log(f"{cfg['name']} fold {args.fold} seed {args.seed}: train {len(tr)} ({meta['n_train_with_mask']} with mask) / valid {len(va)} -> {out}")
    log(f"git {meta['git_commit'][:7]} uncommitted changes: {meta['git_uncommitted_changes']} "
        f"(tracked {meta['git_n_modified_tracked']}, untracked {meta['git_n_untracked']})")

    ds_tr = SegF2Dataset(cache, tr, mode_aug=True)
    ds_va = M2Dataset(cache, va, fixed_mode=0)
    dl_tr = DataLoader(ds_tr, batch_size=cfg["batch_size"], shuffle=True, num_workers=args.num_workers,
                       worker_init_fn=worker_init_f2, pin_memory=True, drop_last=True)
    dl_va = DataLoader(ds_va, batch_size=cfg["batch_size"], shuffle=False, num_workers=args.num_workers,
                       worker_init_fn=worker_init, pin_memory=True)

    model = Model2SegNet(pretrained=True).to(device)
    wb = None
    if args.wandb:
        import wandb
        wb_dir = ROOT / "data" / "wandb"
        wb_dir.mkdir(parents=True, exist_ok=True)
        wb = wandb.init(project=args.wandb_project, dir=str(wb_dir), config=meta, job_type="train", group=args.wandb_group,
                        name=f"{args.wandb_group}/{out.name}")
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
            tr_loss, tr_cls, tr_seg, cell_frac, n_img, tr_s, tr_wait = train_epoch_seg(
                model, dl_tr, optimizer, scaler, criterion, device, grad_acc=cfg["grad_acc"], seg_weight=cfg["seg_weight"], log=log)
            va_loss, va_loss5, logits, va_s, va_wait = val_epoch(model, dl_va, criterion, device)
            met = val_metrics(va, logits)
            util = [u for _, u, _ in gpu.samples[n0:]]
            mem = [m for _, _, m in gpu.samples[n0:]]
            row = {"epoch": epoch, "lr": lr, "train_loss": tr_loss, "train_cls_loss": tr_cls, "train_seg_loss": tr_seg,
                   "seg_counted_cell_frac": cell_frac, "val_loss": va_loss, "val_loss5": va_loss5, **met,
                   "train_s": round(tr_s, 1), "val_s": round(va_s, 1), "epoch_s": round(tr_s + va_s, 1),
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
