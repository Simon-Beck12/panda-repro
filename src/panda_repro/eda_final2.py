"""Helpers for notebook 13 (final_2 plan: fold sizes, time estimate, channels_last test). Visualization only."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from panda_repro.dataset import load_remove_ids
from panda_repro.dataset_m2 import load_rows, split_fold
from panda_repro.report import project_root

ROOT = project_root()
OUT = ROOT / "outputs" / "model2"
REMOVE = OUT / "noise_removed_final2_rad13_08_ka15_10.csv"


def plan_table(n_epochs: int = 30) -> pd.DataFrame:
    """Per fold: slides before/after removal and time estimated from final_1 epoch times scaled by slide counts."""
    rows = load_rows(ROOT / "data" / "cache", ROOT / "data" / "train.csv")
    drop = load_remove_ids(REMOVE)
    kept = rows[~rows.image_id.isin(drop)].reset_index(drop=True)
    cl = load_cl()[0]
    base = cl.loc[cl.run.str.startswith("기본"), "epoch_s"].mean()
    speed = float(base / cl.loc[cl.run == "channels_last", "epoch_s"].iloc[0])
    recs = []
    for f in range(5):
        tr0, va0 = split_fold(rows, f)
        tr, va = split_fold(kept, f)
        log = pd.read_csv(OUT / f"final1_fold{f}_seed1222_ep30" / "log.csv")
        h = (log.train_s.mean() * len(tr) / len(tr0) + log.val_s.mean() * len(va) / len(va0)) * n_epochs / 3600
        recs.append({"fold": f, "학습 (final_1 → final_2)": f"{len(tr0):,} → {len(tr):,}",
                     "검증 (final_1 → final_2)": f"{len(va0):,} → {len(va):,}", "추정 시간(시간)": round(h, 2),
                     "channels_last 추정(시간)": round(h / speed, 2)})
    t = pd.DataFrame(recs)
    t.loc["합계"] = ["", "", "", round(t["추정 시간(시간)"].sum(), 2), round(t["channels_last 추정(시간)"].sum(), 2)]
    return t


def load_cl():
    return pd.read_csv(OUT / "cl_test_summary.csv"), json.loads((OUT / "cl_check.json").read_text())


def check_table(chk) -> pd.DataFrame:
    rows = []
    for k, lab in (("eval_fp32", "예측 fp32"), ("eval_amp_fp16", "예측 AMP fp16")):
        d = chk[k]
        rows += [(lab, "로짓 최대 차이 (channels_last − 기본)", d["max_abs_logit_diff_cl_vs_nchw"]),
                 (lab, "로짓 최대 차이 (기본 − 기본 재계산)", d["max_abs_logit_diff_nchw_vs_nchw"]),
                 (lab, "sigmoid 합 최대 차이", d["max_abs_raw_diff_cl_vs_nchw"]),
                 (lab, f"등급이 바뀐 슬라이드 ({d['n']}장 중)", d["changed_isup_pred"])]
    d = chk["train_step_amp"]
    rows += [("학습 1 step AMP", "기울기 상대 차이 (channels_last − 기본)", d["grad_rel_diff_cl_vs_nchw"]),
             ("학습 1 step AMP", "기울기 상대 차이 (기본 재계산)", d["grad_rel_diff_nchw_repeat"])]
    return pd.DataFrame(rows, columns=["조건", "지표", "값"])


def rng_table(chk) -> pd.DataFrame:
    s = chk["augmentation_rng"]["identical_outputs_with_same_global_seeds"]
    return pd.DataFrame([("final_1 증강, 전역 seed만 고정", f"같은 결과 {sum(s)}/{len(s)}회")], columns=["확인", "결과"])


def plot_speed(summary, ax):
    ax.bar(summary.run, summary.epoch_s, color=["#8C8C8C", "#8C8C8C", "#4C72B0"])
    for k, v in enumerate(summary.epoch_s):
        ax.text(k, v, f"{v:.0f}초", ha="center", va="bottom")
    ax.set_ylabel("1 epoch 시간 (초)"); ax.set_title("final_1 fold 0, 1 epoch (deterministic 켬)")


def plot_metrics(summary, axes):
    for a, col, lab in zip(axes, ["val_loss", "qwk"], ["검증 loss", "검증 QWK"]):
        a.bar(summary.run, summary[col], color=["#8C8C8C", "#8C8C8C", "#4C72B0"])
        for k, v in enumerate(summary[col]):
            a.text(k, v, f"{v:.4f}", ha="center", va="bottom", fontsize=8)
        a.set_title(f"1 epoch {lab} (실행마다 증강 난수가 다름)"); a.tick_params(axis="x", labelsize=8)
        lo, hi = summary[col].min(), summary[col].max()
        a.set_ylim(lo - (hi - lo) * 1.5, hi + (hi - lo) * 0.8)
