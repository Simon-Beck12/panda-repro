"""Helpers for notebook 09 (Model 1, 5 folds). Visualization only."""

from __future__ import annotations

import numpy as np
import pandas as pd

from panda_repro.eda_train import confusion, plot_confusion  # noqa: F401  (re-exported)
from panda_repro.oof import fold_spread, load_logs
from panda_repro.report import project_root

ROOT = project_root()
OUT = ROOT / "outputs" / "model1"
COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2"]


def load():
    oof = pd.read_csv(OUT / "oof_5fold.csv")
    overall = pd.read_csv(OUT / "qwk_overall.csv")
    per_fold = pd.read_csv(OUT / "qwk_per_fold.csv")
    logs = load_logs(ROOT)
    return oof, overall, per_fold, logs


def input_table(oof) -> pd.DataFrame:
    t = pd.crosstab(oof.fold, oof.provider, margins=True)
    t.columns.name = None
    return t


def plot_curves(logs, axes):
    a1, a2, a3 = axes
    for f, d in logs.groupby("fold"):
        c = COLORS[f]
        a1.plot(d.epoch, d.val_loss, color=c, marker="o", ms=2.5, label=f"fold {f}")
        a1.plot(d.epoch, d.train_loss, color=c, ls=":", lw=1)
        a2.plot(d.epoch, d.qwk, color=c, marker="o", ms=2.5, label=f"fold {f}")
        a3.plot(d.epoch, d.qwk_r, color=c, marker="o", ms=2.5, label=f"fold {f} radboud")
        a3.plot(d.epoch, d.qwk_k, color=c, ls="--", lw=1)
    a1.set_title("검증 loss (실선), train loss (점선)"); a1.set_xlabel("epoch"); a1.set_ylabel("BCE"); a1.legend(fontsize=8)
    a2.axhline(0.70, color="red", ls=":", lw=1)
    a2.set_title("검증 QWK (빨간 점선 = 멈춤 기준 0.70)"); a2.set_xlabel("epoch"); a2.legend(fontsize=8)
    a3.set_title("기관별 QWK: radboud (실선), karolinska (파선)"); a3.set_xlabel("epoch")


def per_fold_view(per_fold) -> pd.DataFrame:
    t = per_fold.rename(columns={"n": "장수", "qwk": "QWK", "qwk_karolinska": "QWK karolinska",
                                 "qwk_radboud": "QWK radboud", "acc_pct": "정확도(%)", "mae_raw": "평균 절대 오차"})
    return t.round(4)


def spread_view(per_fold) -> pd.DataFrame:
    return fold_spread(per_fold).round(4)


def plot_fold_qwk(per_fold, overall, ax):
    x = np.arange(len(per_fold)); w = 0.27
    for k, (col, lab, c) in enumerate([("qwk", "전체", "#333333"), ("qwk_karolinska", "karolinska", "#4C72B0"),
                                       ("qwk_radboud", "radboud", "#DD8452")]):
        ax.bar(x + (k - 1) * w, per_fold[col], w, color=c, label=lab)
    oq = float(overall.loc[overall.scope == "all", "qwk"].iloc[0])
    ax.axhline(oq, color="k", ls="--", lw=1, label=f"5 fold OOF 전체 {oq:.3f}")
    ax.set_xticks(x); ax.set_xticklabels([f"fold {f}" for f in per_fold.fold])
    lo = float(per_fold[["qwk", "qwk_karolinska", "qwk_radboud"]].min().min())
    ax.set_ylim(max(0, lo - 0.05), 1.0); ax.set_ylabel("QWK"); ax.legend(fontsize=8, ncol=2)
    ax.set_title("fold별 검증 QWK (epoch 20)")


def plot_pred_dist(oof, ax):
    t = pd.DataFrame({"정답": oof.isup.value_counts().sort_index(),
                      "예측": oof.pred.value_counts().sort_index()}).reindex(range(6), fill_value=0)
    t.plot.bar(ax=ax, rot=0, color=["#8C8C8C", "#4C72B0"])
    ax.set_xlabel("ISUP"); ax.set_ylabel("슬라이드 수"); ax.set_title("5 fold OOF: 정답 vs 예측 등급 분포")


def time_table(logs) -> pd.DataFrame:
    g = logs.groupby("fold")
    return pd.DataFrame({"epoch 수": g.epoch.max(), "학습 시간(분)": (g.epoch_s.sum() / 60).round(1),
                         "GPU img/s": g.gpu_img_per_s.mean().round(1), "대기(%)": g.data_wait_pct.mean().round(1),
                         "GPU 사용률(%)": g.gpu_util_mean.mean().round(0),
                         "최고 QWK": g.qwk.max().round(4),
                         "최고 QWK epoch": g.apply(lambda d: int(d.loc[d.qwk.idxmax(), "epoch"]), include_groups=False)})
