"""final_2 (B1) with a 48 x 48 segmentation auxiliary output. Classification path, schedule and validation are final_2's.

Model: Model2Net + one 1 x 1 conv (1280 -> 3) per center on the B1 feature map (48 x 48 for a 1536 input); each slide
uses the conv of its center. forward(x) returns the 10 classification logits only (validation, OOF, TTA unchanged);
forward(x, center) also returns the (B, 3, 48, 48) segmentation logits.
Loss: BCEWithLogits(10) + SEG_WEIGHT x cross entropy over the cells that are not IGNORE (mean over counted cells of the
batch; 0 when no cell counts). The cross entropy is written out (log_softmax + gather + masked sum) so that the loss
uses only deterministic reductions.
"""

from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from panda_repro.dataset_m2 import prepare_batch
from panda_repro.dataset_m2seg import IGNORE
from panda_repro.train_m2_lib import CFG_FINAL2, Model2Net

SEG_WEIGHT = 0.2
N_SEG = 3
CFG_SEG = CFG_FINAL2 | {
    "name": "final_2_seg", "seg_weight": SEG_WEIGHT,
    "seg_target": "48 x 48 unified mask (0 background, 1 benign, 2 cancer), data/cache/mask48_mode{0,2}.npy",
    "seg_head": "1x1 conv 1280 -> 3 per center (radboud, karolinska) on the B1 feature map",
    "seg_ignore": "no usable mask; tissue cell (raw mean < 240) with mask 0; cell >= 50% covered by Cutout",
    "seg_loss": "cross entropy, mean over counted cells of the batch",
}


class Model2SegNet(Model2Net):
    def __init__(self, pretrained: bool = True, out_dim: int = 10, n_centers: int = 2):
        super().__init__(pretrained=pretrained, out_dim=out_dim)
        ch = self.backbone.num_features
        self.seg = nn.ModuleList([nn.Conv2d(ch, N_SEG, 1) for _ in range(n_centers)])

    def forward(self, x, center=None):
        f = self.backbone.forward_features(x)
        logits = self.head(self.pool(f))
        if center is None:
            return logits
        s = torch.stack([conv(f) for conv in self.seg], dim=1)            # (B, centers, 3, H, W)
        return logits, s[torch.arange(len(x), device=x.device), center]


def seg_loss(seg_logits: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, int]:
    """(mean cross entropy over cells != IGNORE, number of counted cells)."""
    valid = target != IGNORE
    logp = F.log_softmax(seg_logits.float(), dim=1)
    nll = -logp.gather(1, target.clamp(max=N_SEG - 1).long().unsqueeze(1)).squeeze(1)
    n = int(valid.sum())
    return (nll * valid).sum() / max(n, 1), n


def prepare_batch_seg(batch, device, channels_last: bool = False):
    x, y = prepare_batch(batch[:3], device, channels_last)
    return x, y, batch[3].to(device, non_blocking=True), batch[4].to(device, non_blocking=True)


def train_epoch_seg(model, loader, optimizer, scaler, criterion, device, grad_acc: int = 2, seg_weight: float = SEG_WEIGHT,
                    log_every: int = 200, log=print, channels_last: bool = False):
    """train_m2_lib.train_epoch plus the segmentation term. Returns (total, cls, seg) mean losses, counted-cell
    share, images, seconds, data wait."""
    model.train()
    tot, cls, seg, n_cells, n_all = [], [], [], 0, 0
    n_img, wait, t0 = 0, 0.0, time.perf_counter()
    it = iter(loader)
    optimizer.zero_grad(set_to_none=True)
    for step in range(1, len(loader) + 1):
        tw = time.perf_counter()
        batch = next(it)
        wait += time.perf_counter() - tw
        x, y, target, center = prepare_batch_seg(batch, device, channels_last)
        with torch.autocast("cuda", dtype=torch.float16):
            logits, s = model(x, center)
        lc = criterion(logits.float(), y)
        ls, n = seg_loss(s, target)
        loss = lc + seg_weight * ls
        scaler.scale(loss / grad_acc).backward()
        if step % grad_acc == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        tot.append(loss.item())
        cls.append(lc.item())
        seg.append(ls.item())
        n_cells += n
        n_all += target.numel()
        n_img += len(x)
        if step % log_every == 0:
            el = time.perf_counter() - t0
            log(f"  it {step}/{len(loader)} loss {np.mean(tot[-100:]):.4f} cls {np.mean(cls[-100:]):.4f} "
                f"seg {np.mean(seg[-100:]):.4f} {n_img / el:.1f} img/s, data wait {100 * wait / el:.1f}%")
    return (float(np.mean(tot)), float(np.mean(cls)), float(np.mean(seg)), n_cells / max(n_all, 1), n_img,
            time.perf_counter() - t0, wait)
