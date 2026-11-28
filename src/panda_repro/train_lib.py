"""Model 1 (B0) model, schedule and epoch loops. See docs/model1_train_config.md."""

from __future__ import annotations

import math
import subprocess
import threading
import time

import numpy as np
import timm
import torch
import torch.nn as nn

from panda_repro.metrics import qwk

MODEL_NAME = "tf_efficientnet_b0.aa_in1k"
CFG = {  # original Model 1 settings
    "model": MODEL_NAME, "out_dim": 5, "batch_size": 3, "num_workers": 8,
    "init_lr": 1e-4, "warmup_factor": 10, "warmup_epochs": 1, "n_epochs": 30, "save_epoch": 20,
    "mixup_p": 0.3, "seed": 42, "precision": "fp32", "train_mode": "model.eval() (BN frozen)",
}


class Model1Net(nn.Module):
    """EfficientNet-B0 backbone (global average pool) + Linear(1280, 5)."""

    def __init__(self, pretrained: bool = True, out_dim: int = 5):
        super().__init__()
        self.backbone = timm.create_model(MODEL_NAME, pretrained=pretrained, num_classes=0)
        self.fc = nn.Linear(self.backbone.num_features, out_dim)

    def forward(self, x):
        return self.fc(self.backbone(x))


def lr_at_epoch(epoch: int, cfg: dict = CFG) -> float:
    """lr used during 1-based `epoch`: GradualWarmup(x10, 1 epoch) then CosineAnnealing(T=n-1)."""
    base, mult, w = cfg["init_lr"] / cfg["warmup_factor"], cfg["warmup_factor"], cfg["warmup_epochs"]
    e = epoch - 1  # original calls scheduler.step(epoch - 1) at the start of each epoch
    if e < w:
        return base * ((mult - 1.0) * e / w + 1.0)
    t = cfg["n_epochs"] - w
    return base * mult * (1 + math.cos(math.pi * (e - w) / t)) / 2


def preds_from_logits(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    raw = 1 / (1 + np.exp(-logits))
    raw = raw.sum(1)
    return raw, np.round(raw).astype(int)


def train_epoch(model, loader, optimizer, criterion, device, log_every: int = 200, log=print):
    model.eval()  # original Model 1 trains in eval mode (BN statistics frozen, dropout off)
    losses, n_img, t0 = [], 0, time.perf_counter()
    for it, (x, y) in enumerate(loader, 1):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        n_img += len(x)
        if it % log_every == 0:
            log(f"  it {it}/{len(loader)} loss {np.mean(losses[-100:]):.4f} "
                f"{n_img / (time.perf_counter() - t0):.1f} img/s")
    return float(np.mean(losses)), n_img, time.perf_counter() - t0


@torch.no_grad()
def val_epoch(model, loader, criterion, device):
    model.eval()
    losses, logits, t0 = [], [], time.perf_counter()
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        out = model(x)
        losses.append(criterion(out, y).item())
        logits.append(out.float().cpu().numpy())
    return float(np.mean(losses)), np.concatenate(logits), time.perf_counter() - t0


def val_metrics(rows, logits) -> dict:
    raw, pred = preds_from_logits(logits)
    y = rows.isup.values
    out = {"acc": float((pred == y).mean() * 100), "qwk": qwk(y, pred, 6)}
    for pv, k in [("karolinska", "qwk_k"), ("radboud", "qwk_r")]:
        m = (rows.provider == pv).values
        out[k] = qwk(y[m], pred[m], 6) if m.any() else float("nan")
    return out


class GpuSampler:
    """Samples GPU utilization / memory once per `interval` seconds with nvidia-smi."""

    def __init__(self, interval: float = 1.0):
        self.interval, self.samples, self._stop = interval, [], threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        t0 = time.perf_counter()
        while not self._stop.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                                      "--format=csv,noheader,nounits"], capture_output=True, text=True,
                                     timeout=5).stdout.strip().splitlines()[0]
                u, m = (float(v) for v in out.split(","))
                self.samples.append((round(time.perf_counter() - t0, 1), u, m))
            except Exception:
                pass
            self._stop.wait(self.interval)

    def start(self):
        self._t.start()
        return self

    def stop(self):
        self._stop.set()
        self._t.join()
        return self.samples
