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
