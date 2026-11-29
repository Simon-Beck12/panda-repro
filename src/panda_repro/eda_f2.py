"""Helpers for notebook 14 (final_2 augmentation and reproducibility check). Visualization only."""

from __future__ import annotations

import json
import random

import albumentations as A
import numpy as np
import pandas as pd
import torch

from panda_repro.augment_f2 import HOLE, N_HOLES, apply_params, sample_params
from panda_repro.dataset_m2 import F2Dataset, load_rows
from panda_repro.report import project_root, shrink

ROOT = project_root()
OUT = ROOT / "outputs" / "model2"
SIDE = 1536


def load_check():
    return json.loads((OUT / "f2_repro_check.json").read_text())


def metric_table(chk) -> pd.DataFrame:
    t = pd.DataFrame({"1회차": chk["metrics_a"], "2회차": chk["metrics_b"]})
    t["같음"] = t["1회차"] == t["2회차"]
    return t


def equality_table(chk) -> pd.DataFrame:
    return pd.DataFrame([
        ("config.json 같음", chk["config_equal"]), ("지표 전부 같음", chk["metrics_equal"]),
        (f"OOF {chk['oof_rows']:,}행 전부 같음", chk["oof_equal"]),
        ("로짓 최대 절대차", chk["max_abs_logit_diff"]), ("등급이 바뀐 슬라이드", chk["n_pred_changed"]),
        (f"다른 가중치 텐서 (전체 {chk['n_tensors']})", chk["n_tensors_different"]),
        ("가중치 최대 절대차", chk["max_abs_weight_diff"])], columns=["확인", "결과"])


def time_table(chk, n_epochs: int = 30, n_folds: int = 5) -> pd.DataFrame:
    ep = float(np.mean(chk["epoch_s"]))
    return pd.DataFrame([
        ("1 epoch (1회차 / 2회차)", f"{chk['epoch_s'][0]:.0f}초 / {chk['epoch_s'][1]:.0f}초"),
        ("학습 처리량 / Dataset 대기", f"{np.mean(chk['train_img_per_s']):.1f} img/s / {max(chk['data_wait_pct']):.1f}%"),
        (f"fold 하나 {n_epochs} epoch (추정)", f"{ep * n_epochs / 3600:.2f}시간"),
        (f"{n_folds} fold (추정, fold 0 기준)", f"{ep * n_epochs * n_folds / 3600:.1f}시간")], columns=["항목", "값"])


def show_augment(plt, n: int = 4, seed: int = 1222):
    """Cache image, after the worker's geometric transforms, after the GPU pixel augmentation (shown un-inverted)."""
    rows = load_rows(ROOT / "data" / "cache", ROOT / "data" / "train.csv").sample(n, random_state=0).reset_index(drop=True)
    ds = F2Dataset(ROOT / "data" / "cache", rows)
    ds.seed(seed)
    np.random.seed(seed)
    fig, ax = plt.subplots(2, n, figsize=(3.6 * n, 7.6))
    for k in range(n):
        x, _, p = ds[k]
        f = apply_params(x[None].float().div(255.0), p[None])[0].numpy()
        ax[0, k].imshow(shrink(255 - x.numpy(), 384)[0])
        ax[0, k].set_title(f"{rows.image_id[k][:8]}\n워커: 뒤집기·회전 뒤", fontsize=9)
        ax[1, k].imshow(shrink((255 * (1 - f)).astype(np.uint8), 384)[0])
        ax[1, k].set_title(f"GPU: 밝기·대비 {'적용' if p[0] else '없음'}, Cutout {'적용' if p[3] else '없음'}", fontsize=9)
    for a in ax.flat:
        a.axis("off")
    plt.tight_layout(); plt.show()


def hole_maps(n: int = 300, seed: int = 0):
    """Share of draws in which each pixel is dropped: 0.4.1-style Cutout (ours) and 2.x CoarseDropout (before)."""
    rng = random.Random(seed)
    new, done = np.zeros((SIDE, SIDE), np.float32), 0
    while done < n:
        p = sample_params(rng, SIDE, SIDE)
        if not p[3]:
            continue
        m = np.zeros((SIDE, SIDE), bool)
        for k in range(N_HOLES):
            x1, y1, x2, y2 = (int(v) for v in p[4 + 4 * k:8 + 4 * k])
            m[y1:y2, x1:x2] = True
        new += m
        done += 1
    t = A.Compose([A.CoarseDropout(num_holes_range=(N_HOLES, N_HOLES), hole_height_range=(HOLE, HOLE),
                                   hole_width_range=(HOLE, HOLE), fill=0, p=1)])
    t.set_random_seed(seed)
    white, old = np.full((SIDE, SIDE, 3), 255, np.uint8), np.zeros((SIDE, SIDE), np.float32)
    for _ in range(n):
        old += t(image=white)["image"][..., 0] == 0
    return new / n, old / n


def plot_holes(new, old, axes):
    for a, m, title in zip(axes[:2], (old, new), ("이전: 2.x CoarseDropout", "지금: 0.4.1 Cutout 방식")):
        im = a.imshow(shrink((m * 255).astype(np.uint8), 384)[0], cmap="viridis", vmin=0, vmax=80)
        a.set_title(f"{title}\n픽셀이 가려지는 비율 (밝을수록 큼)", fontsize=9); a.axis("off")
    axes[2].plot(old.mean(0), label="이전 (CoarseDropout)", color="#DD8452")
    axes[2].plot(new.mean(0), label="지금 (0.4.1 방식)", color="#4C72B0")
    axes[2].set_xlabel("가로 위치 (px)"); axes[2].set_ylabel("가려지는 비율"); axes[2].set_ylim(0, None)
    axes[2].set_title("가로 위치별 가려지는 비율"); axes[2].legend(fontsize=8)


def edge_table(new, old, w: int = 32) -> pd.DataFrame:
    def edge(m):
        b = np.ones_like(m, bool); b[w:-w, w:-w] = False
        return float(m[b].mean())
    return pd.DataFrame([("이전 (CoarseDropout)", float(old.mean()), edge(old)),
                         ("지금 (0.4.1 방식)", float(new.mean()), edge(new))],
                        columns=["방식", "전체 평균", f"가장자리 {w}px 평균"]).round(4)
