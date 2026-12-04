"""Supplementary check of the segmentation head of the 5 seg runs on their validation slides (not part of the
classification OOF): mode 0, no TTA, fp32, no augmentation; every non-excluded slide of the fold, as in the OOF.

Outputs (refuse to overwrite), all in outputs/model2_seg/:
  seg_head_confusion.csv  fold x center x mask class x predicted class cell counts (cells != IGNORE)
  seg_head_slides.csv     per slide predicted / mask benign and cancer cells
  seg_head_examples.npz   fold 0 examples (per center, ISUP 0 / 3 / 5): image_id, thumb, target, pred, p_cancer
Usage: uv run python scripts/seg_head_eval.py
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from panda_repro import seg_eval as se
from panda_repro.dataset_m2 import load_rows, split_fold
from panda_repro.train_m2seg_lib import Model2SegNet

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "model2_seg"
RUN = "outputs/model2_seg/seg_fold{f}_seed1222_ep30"
CLASSES = ("background", "benign", "cancer")


def main():
    files = {k: OUT / f"seg_head_{k}" for k in ("confusion.csv", "slides.csv", "examples.npz")}
    for p in files.values():
        if p.exists():
            raise SystemExit(f"refusing to overwrite {p}")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda")
    cache = ROOT / "data" / "cache"
    rows = load_rows(cache, ROOT / "data" / "train.csv")
    conf, slides = [], []
    for f in range(5):
        t0 = time.perf_counter()
        _, va = split_fold(rows, f)
        va = va.reset_index(drop=True)
        model = Model2SegNet(pretrained=False).to(device)
        model.load_state_dict(torch.load(ROOT / RUN.format(f=f) / "model_latest.pth", map_location=device))
        model.eval()
        target, pred, pc, thumbs = se.predict_seg(model, cache, va, device)
        for pv in ("radboud", "karolinska"):
            sel = (va.provider == pv).values
            c = se.seg_confusion(target[sel], pred[sel])
            conf += [{"fold": f, "provider": pv, "mask": CLASSES[i], "pred": CLASSES[j], "cells": int(c[i, j])}
                     for i in range(3) for j in range(3)]
        t = se.slide_seg_table(va, target, pred)
        slides.append(t)
        if f == 0:
            ex = se.pick_seg_examples(t)
            np.savez_compressed(files["examples.npz"], image_id=t.image_id.values[ex], provider=t.provider.values[ex],
                                isup=t.isup.values[ex], thumb=thumbs[ex], target=target[ex], pred=pred[ex],
                                p_cancer=pc[ex])
        agree = t.cells_agree.sum() / max(t.cells_counted.sum(), 1)
        print(f"fold {f}: {len(va)} slides, {time.perf_counter() - t0:.0f}s, cell agreement {agree:.4f}", flush=True)
    pd.DataFrame(conf).to_csv(files["confusion.csv"], index=False)
    pd.concat(slides, ignore_index=True).to_csv(files["slides.csv"], index=False)


if __name__ == "__main__":
    main()
