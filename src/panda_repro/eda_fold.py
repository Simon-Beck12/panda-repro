"""Helpers for notebook 08 (fold 0, 20 epochs, original Model 1 settings). Visualization only."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from panda_repro.eda_train import confusion, plot_confusion, plot_gpu  # noqa: F401  (re-exported)
from panda_repro.metrics import qwk
from panda_repro.report import project_root

ROOT = project_root()
RUN = ROOT / "outputs" / "model1" / "fold0_seed42_ep20"


def load(run=RUN):
    cfg = json.loads((run / "config.json").read_text())
    log = pd.read_csv(run / "log.csv")
    oof = pd.read_csv(run / "oof.csv")
    gpu = pd.read_csv(run / "gpu.csv")
    watch = (run / "watch.log").read_text() if (run / "watch.log").exists() else ""
    return cfg, log, oof, gpu, watch


def plot_curves(log, axes):
    a1, a2, a3 = axes
    a1.plot(log.epoch, log.train_loss, marker="o", ms=3, label="train loss (mixup 포함)")
    a1.plot(log.epoch, log.val_loss, marker="o", ms=3, label="검증 loss")
    a1.set_xlabel("epoch"); a1.set_ylabel("BCE"); a1.set_title("loss"); a1.legend()
    a2.plot(log.epoch, log.qwk, marker="o", ms=3, color="k", label="전체")
    a2.plot(log.epoch, log.qwk_k, marker="o", ms=3, label="karolinska")
    a2.plot(log.epoch, log.qwk_r, marker="o", ms=3, label="radboud")
    a2.axhline(0.70, color="red", ls=":", lw=1, label="멈춤 기준 0.70 (epoch 10~)")
    a2.set_xlabel("epoch"); a2.set_ylabel("QWK"); a2.set_title("검증 QWK"); a2.legend(fontsize=8)
    a3.plot(log.epoch, log.lr, marker="o", ms=3, color="#8172B2")
    a3.set_xlabel("epoch"); a3.set_ylabel("lr"); a3.set_title("lr (warmup 1 epoch → cosine T=29)")


def provider_table(oof) -> pd.DataFrame:
    rows = []
    for name, d in [("전체", oof)] + list(oof.groupby("provider")):
        rows.append({"기관": name, "장수": len(d), "QWK": round(qwk(d.isup, d.pred, 6), 4),
                     "정확도(%)": round(100 * (d.isup == d.pred).mean(), 1),
                     "평균 절대 오차": round(float(np.abs(d.isup - d.pred_raw).mean()), 3)})
    return pd.DataFrame(rows)


def plot_pred_dist(oof, axes):
    a1, a2 = axes
    for g in range(6):
        v = oof[oof.isup == g].pred_raw
        a1.hist(v, bins=np.arange(0, 5.01, 0.1), alpha=0.55, label=f"ISUP {g}")
    for t in np.arange(0.5, 5, 1):
        a1.axvline(t, color="0.5", ls=":", lw=0.8)
    a1.set_xlabel("예측값 (sigmoid 합, 0~5)"); a1.set_ylabel("슬라이드 수")
    a1.set_title("정답 등급별 예측값 분포 (점선 = 반올림 경계)"); a1.legend(fontsize=8, ncol=2)
    t = pd.DataFrame({"정답": oof.isup.value_counts().sort_index(),
                      "예측": oof.pred.value_counts().sort_index()}).reindex(range(6), fill_value=0)
    t.plot.bar(ax=a2, rot=0, color=["#8C8C8C", "#4C72B0"])
    a2.set_xlabel("ISUP"); a2.set_ylabel("슬라이드 수"); a2.set_title("정답 vs 예측 등급 분포")


def summary(log) -> pd.DataFrame:
    best = log.loc[log.qwk.idxmax()]
    last = log.iloc[-1]
    return pd.DataFrame([
        ("epoch 수", int(last.epoch)),
        ("마지막 epoch QWK 전체 / karolinska / radboud", f"{last.qwk:.4f} / {last.qwk_k:.4f} / {last.qwk_r:.4f}"),
        ("최고 QWK (epoch)", f"{best.qwk:.4f} (epoch {int(best.epoch)})"),
        ("마지막 검증 loss / 정확도", f"{last.val_loss:.4f} / {last.acc:.1f}%"),
        ("총 학습 시간", f"{log.epoch_s.sum() / 60:.1f}분 (epoch 평균 {log.epoch_s.mean():.0f}초)"),
        ("GPU 처리량 / Dataset 대기 평균", f"{log.gpu_img_per_s.mean():.1f} img/s / {log.data_wait_pct.mean():.1f}%"),
        ("GPU 사용률 평균", f"{log.gpu_util_mean.mean():.0f}%"),
    ], columns=["항목", "값"])
