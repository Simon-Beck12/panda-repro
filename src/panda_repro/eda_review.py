"""Figures and tables of notebook 20 (radboud final_2 errors, blind review sheet). Visualization only."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pandas as pd

from panda_repro.report import project_root

ROOT = project_root()
OUT, IMG = ROOT / "outputs/review_rad", ROOT / "data/review_rad"
GROUPS = {"error": "오차 2등급 이상 (415장)", "control": "대조군: 오차 0 (3,437장)"}
COL = {"error": "#DD8452", "control": "#4C72B0"}


def load():
    return {"m": pd.read_csv(OUT / "metrics.csv"), "thr": json.loads((OUT / "thresholds.json").read_text())}


def cell_table(s: dict) -> pd.DataFrame:
    t = pd.DataFrame(s["thr"]["cells"])
    t["방향"] = t.direction.map({"under": "과소 예측 (예측 < 라벨)", "over": "과대 예측 (예측 > 라벨)"})
    return t.rename(columns={"isup": "라벨 ISUP", "n": "실제 장수", "n_sample": "표본"})[["방향", "라벨 ISUP", "실제 장수", "표본"]]


def blind_jpegs(width: int = 1000):
    """Blind rows in review-id order as JPEG bytes (no label information is read)."""
    out = []
    for p in sorted((IMG / "blind").glob("R*.jpg")):
        a = cv2.imread(str(p))
        a = cv2.resize(a, (width, round(a.shape[0] * width / a.shape[1])), interpolation=cv2.INTER_AREA)
        out.append(cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes())
    return out


def summary_table(s: dict) -> pd.DataFrame:
    m = s["m"]
    rows = []
    for g in ("error", "control"):
        d = m[m.group == g]
        k = d[d["mask"]]
        rows.append({"그룹": GROUPS[g], "장수": len(d), "마스크 있음": int(d["mask"].sum()),
                     "조직 적음 (low_tissue.csv)": f"{d.low_tissue.mean():.1%}", "조직 비율 중앙값 (level 2)": round(d.fg_frac.median(), 3),
                     "조직 칸 수 중앙값 (240 기준, 격자 전체)": d.n_info240_mode0.median(),
                     "펜 의심 (잉크 ≥ 0.05)": f"{d.pen_suspect.mean():.1%}",
                     "흐림 (대조군 하위 5% 미만)": f"{d.blur_low.mean():.1%}", "흐림 점수 중앙값": round(d.blur.median()),
                     "마스크 ISUP = 라벨": f"{(k.d_mask_label == 0).mean():.1%}", "마스크 ISUP이 예측에 더 가까움": f"{(k.mask_closer_to_pred == True).mean():.1%}",
                     "final_2 노이즈 목록": f"{d.in_noise_list.mean():.1%}"})
    return pd.DataFrame(rows).set_index("그룹").T


def error_split_table(s: dict) -> pd.DataFrame:
    e = s["m"][s["m"].group == "error"]
    rows = []
    for name, d in (("과소 예측", e[e.direction == "under"]), ("과대 예측", e[e.direction == "over"]), ("오차 그룹 전체", e)):
        k = d[d["mask"]]
        rows.append({"구분": name, "장수": len(d), "마스크 있음": int(d["mask"].sum()),
                     "마스크 ISUP = 라벨": f"{(k.d_mask_label == 0).mean():.1%}", "마스크 ISUP이 예측에 더 가까움": f"{(k.mask_closer_to_pred == True).mean():.1%}",
                     "final_1도 같은 쪽 2등급 이상": f"{d.final1_same_dir_2plus.mean():.1%}", "C0도 같은 쪽 2등급 이상": f"{d.c0_same_dir_2plus.mean():.1%}",
                     "final_2 노이즈 목록": f"{d.in_noise_list.mean():.1%}"})
    return pd.DataFrame(rows).set_index("구분")


def plot_dists(s: dict, axes):
    m = s["m"]
    for a, (col, xl, log) in zip(axes, (("fg_frac", "조직 비율 (level 2)", False), ("blur", "흐림 점수 (라플라시안 분산 중앙값)", True),
                                        ("ink_max", "잉크 비율 최대값", False))):
        for g in ("control", "error"):
            v = np.sort(m.loc[m.group == g, col].dropna().values)
            a.plot(v, np.arange(1, len(v) + 1) / len(v), color=COL[g], label=GROUPS[g])
        if col == "blur":
            a.axvline(s["thr"]["blur_threshold"], color="k", ls="--", lw=0.8, label=f"흐림 기준 {s['thr']['blur_threshold']:.0f}")
            a.set_xscale("log")
        if col == "ink_max":
            a.axvline(0.05, color="k", ls="--", lw=0.8, label="펜 의심 기준 0.05"); a.set_xscale("symlog", linthresh=0.01); a.set_xlim(left=0)
        a.set_xlabel(xl); a.set_ylabel("누적 비율"); a.legend(fontsize=8); a.grid(alpha=0.3)


def plot_mask_vs_label(s: dict, axes):
    m = s["m"][s["m"]["mask"]]
    for a, g in zip(axes, ("error", "control")):
        d = m[m.group == g]
        t = pd.crosstab(d.isup, d.mask_isup.astype(int)).reindex(index=range(6), columns=range(6), fill_value=0)
        a.imshow(t.values / t.values.sum(1, keepdims=True).clip(min=1), cmap="Blues", vmin=0, vmax=1)
        for i in range(6):
            for j in range(6):
                a.text(j, i, t.values[i, j], ha="center", va="center", fontsize=8)
        a.set_xticks(range(6)); a.set_yticks(range(6)); a.set_xlabel("마스크로 추정한 ISUP"); a.set_ylabel("라벨 ISUP")
        a.set_title(f"{GROUPS[g]}, 마스크 있는 {len(d):,}장\n(색: 행 비율, 숫자: 장수)", fontsize=10)


# ---------------------------------------------------------------- notebook 21: two-stage review, bootstrap intervals
def stage1_jpegs(width: int = 800):
    out = []
    for p in sorted((IMG / "stage1").glob("R*.jpg")):
        a = cv2.imread(str(p))
        a = cv2.resize(a, (width, round(a.shape[0] * width / a.shape[1])), interpolation=cv2.INTER_AREA)
        out.append(cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes())
    return out


def load_boot() -> pd.DataFrame:
    return pd.read_csv(OUT / "bootstrap_diff.csv")


def boot_view(t: pd.DataFrame) -> pd.DataFrame:
    def fmt(r, v):
        return f"{v:.1%}" if r.stat == "mean" else (f"{v:,.0f}" if r.metric == "blur" else f"{v:.4f}")
    rows = []
    for r in t.itertuples():
        sign = lambda v: ("+" if v >= 0 else "−") + (f"{abs(v) * 100:.1f}%p" if r.stat == "mean" else fmt(r, abs(v)))
        rows.append({"지표": r.name, "오차 그룹 (415장)": fmt(r, r.error), "대조군 (3,437장)": fmt(r, r.control),
                     "차이 (오차 − 대조)": sign(r.diff), "95% 구간": f"[{sign(r.ci_lo)}, {sign(r.ci_hi)}]",
                     "구간이 0을 포함": r.ci_lo <= 0 <= r.ci_hi})
    return pd.DataFrame(rows).set_index("지표")


def plot_boot(t: pd.DataFrame, axes, stat: str):
    d = t[t.stat == stat].reset_index(drop=True)
    for a, r in zip(axes, d.itertuples()):
        k = 100 if stat == "mean" else 1
        a.axvline(0, color="k", lw=0.8)
        a.errorbar(r.diff * k, 0, xerr=[[(r.diff - r.ci_lo) * k], [(r.ci_hi - r.diff) * k]], fmt="o", color="#DD8452", capsize=5)
        lab = f"{r.diff * k:+.1f}%p" if stat == "mean" else (f"{r.diff:+,.0f}" if r.metric == "blur" else f"{r.diff:+.4f}")
        a.text(r.diff * k, 0.12, lab.replace("-", "−"), ha="center", fontsize=9)
        span = max(abs(r.ci_lo), abs(r.ci_hi)) * k * 1.4
        a.set_xlim(-span, span); a.set_ylim(-0.5, 0.5); a.set_yticks([])
        a.set_xlabel("오차 그룹 − 대조군" + (" (%p)" if stat == "mean" else "")); a.set_title(r.name, fontsize=10)
