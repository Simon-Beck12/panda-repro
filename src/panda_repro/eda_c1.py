"""Helpers for notebook 12 (C1: Model 1 retrained without the B1-OOF noise list). Visualization only."""

from __future__ import annotations

import numpy as np
import pandas as pd

from panda_repro.eda_train import plot_confusion  # noqa: F401
from panda_repro.report import project_root

ROOT = project_root()
C0 = ROOT / "outputs" / "model1"
C1 = ROOT / "outputs" / "model1_c1"
REMOVE = ROOT / "outputs" / "model2" / "noise_removed_model1_thresh16.csv"


def load():
    c1_all = pd.read_csv(C1 / "oof_all_10615.csv")
    c0 = pd.read_csv(C0 / "oof_5fold.csv")
    removed = pd.read_csv(REMOVE)
    c0 = c0.assign(removed=c0.image_id.isin(set(removed.image_id)))
    abc = pd.read_csv(C1 / "qwk_abc.csv")
    per_fold = pd.read_csv(C1 / "qwk_per_fold.csv")
    logs1 = pd.concat([pd.read_csv(C1 / f"fold{f}_seed42_ep20" / "log.csv").assign(fold=f) for f in range(5)],
                      ignore_index=True)
    logs0 = pd.concat([pd.read_csv(C0 / f"fold{f}_seed42_ep20" / "log.csv").assign(fold=f) for f in range(5)],
                      ignore_index=True)
    return c1_all, c0, removed, abc, per_fold, logs1, logs0


def removed_summary(c0) -> pd.DataFrame:
    t = pd.crosstab(c0.provider, c0.removed, margins=True)
    t.columns = ["남음", "제거", "합계"]
    t["제거 비율(%)"] = (100 * t["제거"] / t["합계"]).round(2)
    return t


def fold_compare(logs1, logs0) -> pd.DataFrame:
    """Last-epoch validation QWK per fold (each on its own validation set: C0 all slides, C1 kept slides)."""
    a = logs0.groupby("fold").last()[["qwk", "qwk_k", "qwk_r"]].add_prefix("C0 ")
    b = logs1.groupby("fold").last()[["qwk", "qwk_k", "qwk_r"]].add_prefix("C1 ")
    t = pd.concat([a, b], axis=1).round(4)
    t["C1 학습 시간(분)"] = (logs1.groupby("fold").epoch_s.sum() / 60).round(1)
    return t


def plot_gap_c0(c0, axes):
    """Per provider: |label - B0 C0 OOF prediction| (sigmoid sum), removed vs kept slides."""
    gap = (c0.isup - c0.pred_raw).abs()
    bins = np.arange(0, 5.01, 0.1)
    for a, pv in zip(axes, ("karolinska", "radboud")):
        m = c0.provider == pv
        a.hist(gap[m & ~c0.removed], bins=bins, color="#4C72B0", alpha=0.75, label="남은 슬라이드")
        a.hist(gap[m & c0.removed], bins=bins, color="#C44E52", alpha=0.75, label="제거된 슬라이드(B1 OOF 기준)")
        a.set_yscale("log"); a.set_xlabel("|ISUP − B0 C0 OOF 예측|"); a.set_ylabel("슬라이드 수 (로그)")
        a.set_title(f"{pv}"); a.legend(fontsize=8)


def plot_isup_by_provider(c0, axes):
    """Per provider: ISUP distribution of all slides vs removed slides (as % of each set)."""
    for a, pv in zip(axes, ("karolinska", "radboud")):
        d = c0[c0.provider == pv]
        t = pd.DataFrame({"전체": d.isup.value_counts(normalize=True).sort_index() * 100,
                          "제거된 슬라이드": d[d.removed].isup.value_counts(normalize=True).sort_index() * 100,
                          "남은 슬라이드": d[~d.removed].isup.value_counts(normalize=True).sort_index() * 100}
                         ).reindex(range(6), fill_value=0)
        t.plot.bar(ax=a, rot=0, color=["#8C8C8C", "#C44E52", "#4C72B0"])
        a.set_xlabel("ISUP"); a.set_ylabel("비율 (%)"); a.set_title(f"{pv}: ISUP 분포")


# ---- section 3-2: original inference (mode 0 + mode 2 average, TTA 12) ------------------------------------
def load_tta():
    c0t = pd.read_csv(C0 / "oof_tta_all_10615.csv")
    c1t = pd.read_csv(C1 / "oof_tta_all_10615.csv")
    abc_t = pd.read_csv(C1 / "qwk_abc_tta.csv")
    return c0t, c1t, abc_t


def abc_compare(abc, abc_t) -> pd.DataFrame:
    """a/b/c QWK with the training-time prediction (mode 0, no TTA) next to the original inference."""
    a = abc.set_index("평가")[["n", "전체", "karolinska", "radboud"]]
    b = abc_t.set_index("평가")[["전체", "karolinska", "radboud"]]
    t = pd.concat([a, b.add_suffix(" (TTA)")], axis=1)
    for c in ("전체", "karolinska", "radboud"):
        t[f"{c} 변화"] = t[f"{c} (TTA)"] - t[c]
    return t.round(4)


def plot_abc(abc, abc_t, ax):
    labels = ["(a) C1 남은", "(b) C1 전체", "(c) C0 남은"]
    x = np.arange(3); w = 0.38
    ax.bar(x - w / 2, abc["전체"], w, color="#9DB4D8", label="mode 0, TTA 없음")
    ax.bar(x + w / 2, abc_t["전체"], w, color="#4C72B0", label="mode 0·2 + TTA 12")
    for xi, (v1, v2) in enumerate(zip(abc["전체"], abc_t["전체"])):
        ax.text(xi - w / 2, v1, f"{v1:.4f}", ha="center", va="bottom", fontsize=8)
        ax.text(xi + w / 2, v2, f"{v2:.4f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0.85, 0.95); ax.set_ylabel("QWK (전체)")
    ax.set_title("추론 방식별 a·b·c QWK"); ax.legend(fontsize=8)
