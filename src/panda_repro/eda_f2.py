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


# ---------------------------------------------------------------- final_2 OOF results
F2 = ROOT / "outputs" / "model2_final2"
C_1, C_2 = "#DD8452", "#4C72B0"


def load_summary() -> dict:
    names = ("qwk_vs_final1", "qwk_per_fold", "qwk_posthoc", "error_table", "missing_slides")
    return {k: pd.read_csv(F2 / f"{k}.csv") for k in names}


def run_table() -> pd.DataFrame:
    rows = []
    for f in range(5):
        d = F2 / f"final2_fold{f}_seed1222_ep30"
        cfg, lg = json.loads((d / "config.json").read_text()), pd.read_csv(d / "log.csv")
        last = lg.iloc[-1]
        rows.append({"fold": f, "학습": cfg["n_train"], "검증": cfg["n_valid"], "epoch": len(lg),
                     "학습+검증 시간": f"{lg.epoch_s.sum() / 3600:.2f}시간", "마지막 val_loss": round(last.val_loss, 4),
                     "마지막 QWK (mode 0, TTA 없음, 남은 장)": round(last.qwk, 4)})
    return pd.DataFrame(rows)


def show_table(t: pd.DataFrame) -> pd.DataFrame:
    """Readable score table: differences signed, interval in one column."""
    o = t.copy()
    if "ci_lo" in o:
        o["차이 95% 구간"] = [f"[{a:+.4f}, {b:+.4f}]" for a, b in zip(o.ci_lo, o.ci_hi)]
        o = o.drop(columns=["ci_lo", "ci_hi"])
    o["diff"] = o["diff"].map("{:+.4f}".format)
    return o.rename(columns={"slides": "슬라이드", "provider": "기관", "n": "장수", "qwk_final1": "final_1",
                             "qwk_final2": "final_2", "diff": "차이", "chosen_by": "고른 모델"}).round(4)


def plot_curves(axes):
    for f in range(5):
        lg = pd.read_csv(F2 / f"final2_fold{f}_seed1222_ep30" / "log.csv")
        axes[0].plot(lg.epoch, lg.val_loss, label=f"fold {f}")
        axes[1].plot(lg.epoch, lg.qwk, label=f"fold {f}")
    axes[0].set_title("검증 loss"); axes[1].set_title("검증 QWK (mode 0, TTA 없음, 남은 장)")
    for a in axes:
        a.set_xlabel("epoch"); a.legend(fontsize=8); a.grid(alpha=0.3)


def plot_diff(s: dict, ax):
    """QWK(final_2) - QWK(final_1) with the 95% slide-bootstrap interval, one row per slide set."""
    t = s["qwk_vs_final1"]
    t = t[t.slides != "제거한 장"].assign(name=lambda d: d.slides + " · " + d.provider.replace("전체", "두 기관"))
    p = s["qwk_posthoc"].assign(name=lambda d: "[추가 분석] " + d.chosen_by + " 기준")
    d = pd.concat([t, p], ignore_index=True)
    y = np.arange(len(d))[::-1]
    col = [C_2] * len(t) + ["#888888"] * len(p)
    for i in range(len(d)):
        ax.plot([d.ci_lo[i], d.ci_hi[i]], [y[i], y[i]], color=col[i], lw=2)
        ax.plot(d["diff"][i], y[i], "o", color=col[i], ms=7)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(y, [f"{n} ({k:,}장)" for n, k in zip(d.name, d.n)], fontsize=9)
    ax.set_xlabel("QWK 차이 (final_2 − final_1), 선: 슬라이드 부트스트랩 95% 구간")
    ax.set_title("같은 슬라이드로 비교한 QWK 차이 (회색: 결과 확인 후 추가 분석)")
    ax.grid(axis="x", alpha=0.3)


def plot_errors(s: dict, axes):
    t = s["error_table"]
    t = t[t.provider == "전체"]
    cols, labels = ["n_err1", "n_err2", "n_err3plus"], ["1등급", "2등급", "3등급 이상"]
    for a, name in zip(axes, ("전체", "남은 장")):
        for k, c in ((1, C_1), (2, C_2)):
            v = t[(t.slides == name) & (t.model == f"final_{k}")][cols].iloc[0].values
            bars = a.bar(np.arange(3) + (k - 1.5) * 0.38, v, 0.36, color=c, label=f"final_{k}")
            a.bar_label(bars, fontsize=9)
        a.set_xticks(range(3), labels); a.set_xlabel("예측과 라벨의 차이"); a.set_ylabel("슬라이드 수")
        a.set_title(f"틀린 슬라이드 수: {name}"); a.legend()


# ---------------------------------------------------------------- 0.5 : 0.5 OOF averages
ENS = ROOT / "outputs" / "ensemble"


def load_ensemble() -> dict:
    return {k: pd.read_csv(ENS / f"{k}.csv") for k in ("qwk_table", "diff_table", "error_corr")}


def ensemble_table(s: dict) -> pd.DataFrame:
    t = s["qwk_table"].copy()
    t["95% 구간"] = [f"[{a:.4f}, {b:.4f}]" for a, b in zip(t.ci_lo, t.ci_hi)]
    return t.rename(columns={"provider": "기관", "model": "모델", "n": "장수", "qwk": "QWK", "n_err1": "1등급 오차",
                             "n_err2plus": "2등급 이상 오차", "accuracy": "정답률"})[
        ["기관", "모델", "장수", "QWK", "95% 구간", "1등급 오차", "2등급 이상 오차", "정답률"]].round(4)


def ensemble_diff_table(s: dict) -> pd.DataFrame:
    t = s["diff_table"].copy()
    short = lambda v: v.split(" ")[0]  # (a), (b), C0, C1, final_2
    t["비교"] = t.a.map(short) + " − " + t.b.map(short)
    t["차이"] = t["diff"].map("{:+.4f}".format)
    t["95% 구간"] = [f"[{a:+.4f}, {b:+.4f}]" for a, b in zip(t.ci_lo, t.ci_hi)]
    return t.rename(columns={"provider": "기관"})[["비교", "기관", "차이", "95% 구간"]].sort_values(
        "비교", kind="stable").reset_index(drop=True)


def ensemble_corr_table(s: dict) -> pd.DataFrame:
    return s["error_corr"].rename(columns={
        "provider": "기관", "n": "장수", "corr_C0_F2": "오차 상관 C0·final_2", "corr_C1_F2": "오차 상관 C1·final_2",
        "mean_err_C0": "평균 오차 C0", "mean_err_C1": "평균 오차 C1", "mean_err_F2": "평균 오차 final_2"}).round(4)


def plot_ensemble(s: dict, axes):
    """QWK with 95% intervals per provider (single models grey, averages blue)."""
    t = s["qwk_table"]
    for a, pv in zip(axes, ("전체", "karolinska", "radboud")):
        d = t[t.provider == pv].reset_index(drop=True)
        y = np.arange(len(d))[::-1]
        for i in range(len(d)):
            c = C_2 if d.key[i] in ("A", "B") else "#888888"
            a.plot([d.ci_lo[i], d.ci_hi[i]], [y[i], y[i]], color=c, lw=2)
            a.plot(d.qwk[i], y[i], "o", color=c, ms=7)
            a.text(d.qwk[i], y[i] + 0.15, f"{d.qwk[i]:.4f}", ha="center", fontsize=8)
        a.set_yticks(y, d.model if pv == "전체" else [""] * len(d), fontsize=9)
        a.set_ylim(-0.6, len(d) - 0.4); a.set_xlabel("QWK, 선: 95% 부트스트랩 구간")
        a.set_title(f"{pv} ({d.n[0]:,}장)"); a.grid(axis="x", alpha=0.3)


def plot_ensemble_diff(s: dict, ax):
    t = s["diff_table"]
    t = t[~t.a.str.startswith("C1")].assign(s=lambda d: d.a.str.slice(0, 3) + " − " + d.b.map(
        lambda v: "(b)" if v.startswith("(b)") else v.split(" ")[0]))
    col = {"전체": "black", "karolinska": C_1, "radboud": C_2}
    names = list(dict.fromkeys(t.s))
    for j, (pv, c) in enumerate(col.items()):
        d = t[t.provider == pv].set_index("s").loc[names]
        y = np.arange(len(names))[::-1] + (1 - j) * 0.22
        ax.hlines(y, d.ci_lo, d.ci_hi, color=c, lw=2)
        ax.plot(d["diff"], y, "o", color=c, ms=6, label=pv)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(np.arange(len(names))[::-1], names)
    ax.set_xlabel("짝지은 QWK 차이, 선: 95% 부트스트랩 구간"); ax.legend(fontsize=9); ax.grid(axis="x", alpha=0.3)
    ax.set_title("같은 슬라이드에서 짝지어 비교한 QWK 차이")
