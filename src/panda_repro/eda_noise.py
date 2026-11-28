"""Helpers for notebook 11 (final_1 5 folds, OOF, noise-removal lists). Visualization only."""

from __future__ import annotations

import numpy as np
import pandas as pd

from panda_repro.eda_train import confusion, plot_confusion  # noqa: F401
from panda_repro.noise import THRESH_KA, THRESH_MODEL1, THRESH_RAD
from panda_repro.report import project_root

ROOT = project_root()
OUT = ROOT / "outputs" / "model2"
COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2"]


def load():
    oof = pd.read_csv(OUT / "final1_oof.csv")
    oof["gap"] = (oof.isup - oof.probs_raw).abs()
    r1 = pd.read_csv(OUT / "noise_removed_model1_thresh16.csv")
    r2 = pd.read_csv(OUT / "noise_removed_final2_rad13_08_ka15_10.csv")
    table = pd.read_csv(OUT / "noise_removal_table.csv")
    per_fold = pd.read_csv(OUT / "final1_qwk_per_fold.csv")
    logs = pd.concat([pd.read_csv(OUT / f"final1_fold{f}_seed1222_ep30" / "log.csv").assign(fold=f) for f in range(5)],
                     ignore_index=True)
    watch = {f: (OUT / f"final1_fold{f}_seed1222_ep30" / "watch.log").read_text() for f in range(5)}
    return oof, r1, r2, table, per_fold, logs, watch


def time_table(logs) -> pd.DataFrame:
    g = logs.groupby("fold")
    return pd.DataFrame({"epoch 수": g.epoch.max(), "학습 시간(시간)": (g.epoch_s.sum() / 3600).round(2),
                         "img/s": g.train_img_per_s.mean().round(1), "대기(%)": g.data_wait_pct.mean().round(1),
                         "GPU 메모리 최대(GB)": (g.gpu_mem_max_mb.max() / 1024).round(1),
                         "마지막 epoch QWK": g.qwk.last().round(4)})


def plot_curves(logs, axes):
    a1, a2 = axes
    for f, d in logs.groupby("fold"):
        a1.plot(d.epoch, d.val_loss, color=COLORS[f], marker="o", ms=2, label=f"fold {f}")
        a1.plot(d.epoch, d.train_loss, color=COLORS[f], ls=":", lw=1)
        a2.plot(d.epoch, d.qwk, color=COLORS[f], marker="o", ms=2, label=f"fold {f}")
    a1.set_title("검증 loss(10칸, 실선), train loss(점선)"); a1.set_xlabel("epoch"); a1.legend(fontsize=8)
    a2.axhline(0.70, color="red", ls=":", lw=1)
    a2.set_title("검증 QWK (mode 0, TTA 없음; 빨간 점선 = 멈춤 기준)"); a2.set_xlabel("epoch"); a2.legend(fontsize=8)


def plot_gap(oof, axes):
    """Gap distribution per provider with thresholds."""
    for a, pv, th in [(axes[0], "karolinska", THRESH_KA), (axes[1], "radboud", THRESH_RAD)]:
        d = oof[oof.provider == pv]
        a.hist(d.gap, bins=np.arange(0, 5.01, 0.1), color="#4C72B0", alpha=0.8)
        a.axvline(THRESH_MODEL1, color="red", lw=1.5, label=f"Model 1 기준 {THRESH_MODEL1}")
        for g, t in enumerate(th):
            a.axvline(t, color="orange", ls=":", lw=1)
        a.set_yscale("log"); a.set_xlabel("|ISUP − probs_raw|"); a.set_ylabel("슬라이드 수 (로그)")
        a.set_title(f"{pv}: final_2 기준(주황 점선) {th}"); a.legend(fontsize=8)


def plot_removed_by_grade(oof, r1, r2, ax):
    n = oof.groupby(["provider", "isup"]).size()
    rows = []
    for name, r in [("Model 1용", r1), ("final_2용", r2)]:
        c = r.groupby(["provider", "isup"]).size().reindex(n.index, fill_value=0)
        rows.append((100 * c / n).rename(name))
    t = pd.concat(rows, axis=1).unstack(0)
    t.plot.bar(ax=ax, rot=0, color=["#9DB4D8", "#4C72B0", "#F5C59F", "#DD8452"])
    ax.set_xlabel("ISUP"); ax.set_ylabel("제거 비율 (%)"); ax.set_title("기관 × 등급별 제거 비율")
    ax.legend([f"{a} {b}" for a, b in t.columns], fontsize=8)
