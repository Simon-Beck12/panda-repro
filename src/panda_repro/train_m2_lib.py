"""Model 2 (B1) model, schedule, epoch loops and OOF prediction. See docs/model2_train_config.md.

Model 1 code (train_lib.py) is not changed; GpuSampler / preds helpers are reused from it.
"""

from __future__ import annotations

import math
import time

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from panda_repro.dataset_m2 import prepare_batch
from panda_repro.metrics import qwk
from panda_repro.train_lib import GpuSampler  # noqa: F401  (re-exported)

MODEL_NAME = "tf_efficientnet_b1.aa_in1k"
CFG_FINAL1 = {  # src/configs/final_1.yaml
    "name": "final_1", "model": MODEL_NAME, "out_dim": 10, "pool": "gem", "seed": 1222,
    "batch_size": 6, "grad_acc": 2, "num_workers": 4, "lr": 3e-5, "warmup_factor": 10, "warmup_epochs": 1,
    "n_epochs": 30, "precision": "AMP fp16 (torch.autocast + GradScaler; original apex O1)",
    "train_mode": "model.train() (frozen_bn False)", "mode_aug": True, "weights_used": "latest (last epoch)",
}


CFG_FINAL2 = CFG_FINAL1 | {  # src/configs/final_2.yaml: same training settings, cleaned labels, different augmentation
    "name": "final_2", "labels": "final_1 OOF noise list (radboud [1.3,0.8,0.8,0.8,0.8,1.3], karolinska [1.5,1.0,1.0,1.0,1.0,1.5])",
}


class GeM(nn.Module):
    def __init__(self, p: float = 3.0, eps: float = 1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x):
        return F.avg_pool2d(x.clamp(min=self.eps).pow(self.p), (x.size(-2), x.size(-1))).pow(1.0 / self.p)


class SEBlock(nn.Module):
    def __init__(self, ch: int, r: int = 8):
        super().__init__()
        self.linear_1 = nn.Linear(ch, ch // r)
        self.linear_2 = nn.Linear(ch // r, ch)

    def forward(self, x):
        return x * torch.sigmoid(self.linear_2(F.relu(self.linear_1(x), inplace=True)))


class Model2Net(nn.Module):
    """B1 features -> GeM -> Flatten -> SEBlock(r=8) -> Dropout(0.5) -> Linear(1280, 10)."""

    def __init__(self, pretrained: bool = True, out_dim: int = 10):
        super().__init__()
        self.backbone = timm.create_model(MODEL_NAME, pretrained=pretrained, num_classes=0, global_pool="")
        ch = self.backbone.num_features
        self.pool = GeM()
        self.head = nn.Sequential(nn.Flatten(), SEBlock(ch), nn.Dropout(), nn.Linear(ch, out_dim))

    def forward(self, x):
        return self.head(self.pool(self.backbone.forward_features(x)))


def lr_at_epoch(epoch: int, cfg: dict = CFG_FINAL1) -> float:
    """1-based epoch: GradualWarmup(x10, 1 epoch) then CosineAnnealingLR(T_max=n_epochs), stepped per epoch.

    epoch 1: lr; epoch k >= 2: lr * 10 * (1 + cos(pi * (k - 2) / n_epochs)) / 2.
    """
    base, mult, w = cfg["lr"], cfg["warmup_factor"], cfg["warmup_epochs"]
    e = epoch - 1
    if e < w:
        return base * ((mult - 1.0) * e / w + 1.0)
    return base * mult * (1 + math.cos(math.pi * (e - w) / cfg["n_epochs"])) / 2


def train_epoch(model, loader, optimizer, scaler, criterion, device, grad_acc: int = 2,
                log_every: int = 200, log=print, channels_last: bool = False):
    """AMP fp16, gradient accumulation (loss / grad_acc, step every grad_acc batches, like Lightning 0.8)."""
    model.train()
    losses, n_img, wait, t0 = [], 0, 0.0, time.perf_counter()
    it = iter(loader)
    optimizer.zero_grad(set_to_none=True)
    for step in range(1, len(loader) + 1):
        tw = time.perf_counter()
        batch = next(it)
        wait += time.perf_counter() - tw
        x, y = prepare_batch(batch, device, channels_last)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = criterion(model(x).float(), y)
        scaler.scale(loss / grad_acc).backward()
        if step % grad_acc == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        losses.append(loss.item())
        n_img += len(x)
        if step % log_every == 0:
            el = time.perf_counter() - t0
            log(f"  it {step}/{len(loader)} loss {np.mean(losses[-100:]):.4f} "
                f"{n_img / el:.1f} img/s, data wait {100 * wait / el:.1f}%")
    return float(np.mean(losses)), n_img, time.perf_counter() - t0, wait


@torch.no_grad()
def val_epoch(model, loader, criterion, device, channels_last: bool = False):
    model.eval()
    losses, losses5, logits, wait, t0 = [], [], [], 0.0, time.perf_counter()
    it = iter(loader)
    for _ in range(len(loader)):
        tw = time.perf_counter()
        batch = next(it)
        wait += time.perf_counter() - tw
        x, y = prepare_batch(batch, device, channels_last)
        with torch.autocast("cuda", dtype=torch.float16):
            out = model(x).float()
        losses.append(criterion(out, y).item())
        losses5.append(criterion(out[:, :5], y[:, :5]).item())
        logits.append(out.cpu().numpy())
    return float(np.mean(losses)), float(np.mean(losses5)), np.concatenate(logits), time.perf_counter() - t0, wait


def isup_from_logits(logits: np.ndarray):
    raw = (1 / (1 + np.exp(-logits[:, :5]))).sum(1)
    return raw, np.round(raw).astype(int)


def val_metrics(rows, logits) -> dict:
    raw, pred = isup_from_logits(logits)
    y = rows.isup.values
    out = {"acc": float((pred == y).mean() * 100), "qwk": qwk(y, pred, 6)}
    for pv, k in [("karolinska", "qwk_k"), ("radboud", "qwk_r")]:
        m = (rows.provider == pv).values
        out[k] = qwk(y[m], pred[m], 6) if m.any() else float("nan")
    return out


# ---- OOF prediction (kernel.py local mode) ----------------------------------------------------
def tta_views(x):
    """ttach Compose([HorizontalFlip, VerticalFlip, Rotate90([0, 90, 180])]) -> 12 views (NCHW)."""
    for h in (False, True):
        xh = x.flip(3) if h else x
        for v in (False, True):
            xv = xh.flip(2) if v else xh
            for k in (0, 1, 2):
                yield torch.rot90(xv, k, dims=(2, 3)) if k else xv


@torch.no_grad()
def predict_tta(model, x, amp: bool = False):
    """Mean of logits over the 12 TTA views (ttach merge_mode='mean'); returns (B, 10) logits."""
    acc = None
    for xa in tta_views(x):
        if amp:
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(xa).float()
        else:
            out = model(xa)
        acc = out if acc is None else acc + out
    return acc / 12.0
