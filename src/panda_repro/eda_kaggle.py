"""Helpers for notebook 15 (Kaggle submission plan and local check of kaggle_infer.py). Visualization only."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from panda_repro import kaggle_infer as k
from panda_repro.cache import open_cache, read_png_rgb
from panda_repro.report import project_root, shrink
from panda_repro.tiles_m2 import open_cache as open_cache_m2

ROOT = project_root()
OUT = ROOT / "outputs" / "kaggle_check"
SETS = {"c0": "C0", "c1": "C1", "f2": "final_2"}
COL = {"c0": "#888888", "c1": "#DD8452", "f2": "#4C72B0"}


def load():
    return {"summary": json.loads((OUT / "summary.json").read_text()), "values": pd.read_csv(OUT / "values.csv"),
            "sample": pd.read_csv(OUT / "sample.csv"), "raw": pd.read_csv(OUT / "raw_all.csv")}


def structure_table() -> pd.DataFrame:
    return pd.DataFrame([
        ("Model 1 (B0)", "fold 0과 5 fold 평균을 반씩 (fold 0 가중치 0.6, 나머지 0.1씩)", "C1, 같은 가중치", "C0, 같은 가중치"),
        ("Model 2 (B1)", "final_2 fold 1·4·5 평균", "final_2 fold 0·3·4 평균", "(a)와 같음"),
        ("mode / TTA", "mode 0·2 평균 / 12개 (Model 1은 50장 초과일 때만)", "mode 0·2 평균 / 12개", "(a)와 같음"),
        ("결합", "0.5:0.5 (p_w 0.5) → np.round", "같음", "같음"),
        ("정밀도", "fp32", "fp32", "fp32"),
        ("비교 기준 점수", "public 0.894 / private 0.939", "미제출", "미제출")],
        columns=["항목", "원본 submitted_notebook", "(a) 원본 재현", "(b) 비교"])


def weights_table() -> pd.DataFrame:
    mb = lambda files: sum((ROOT / "data" / "kaggle_weights" / f).stat().st_size for f in files) / 1e6
    c1, c0 = [f"c1_fold{f}.pth" for f in range(5)], [f"c0_fold{f}.pth" for f in range(5)]
    f2 = [f"f2_fold{f}.pth" for f in k.F2_FOLDS]
    rows = [("C1 fold 0~4", c1, "(a)"), ("C0 fold 0~4", c0, "(b)"), ("final_2 fold 0·3·4", f2, "(a), (b)"),
            ("(a) 합계", c1 + f2, "(a)"), ("(b) 합계", c0 + f2, "(b)"), ("전체 (데이터셋 1개)", c1 + c0 + f2, "둘 다")]
    return pd.DataFrame([(n, len(f), round(mb(f), 1), u) for n, f, u in rows], columns=["묶음", "파일 수", "MB (100만 byte)", "쓰는 제출"])


def time_table(s: dict, n_slides: int = 1000, ratios=(6, 10)) -> pd.DataFrame:
    sec = {m: s["summary"]["cli"][m]["seconds"] / s["summary"]["n"] for m in ("c1", "c0")}
    rows = []
    for m, name in (("c1", "(a) C1 + final_2"), ("c0", "(b) C0 + final_2")):
        h = [sec[m] * r * n_slides / 3600 for r in ratios]
        rows.append((name, round(sec[m], 2), f"{sec[m] * n_slides / 60:.0f}분", f"{h[0]:.1f}~{h[1]:.1f}시간",
                     f"{h[0] / 2:.1f}~{h[1] / 2:.1f}시간"))
    return pd.DataFrame(rows, columns=["제출", "5090 실측 초/장 (모델 읽기 포함)", f"5090 {n_slides:,}장", "T4 1장 (추정)", "T4 2장 (추정)"])


def check_table(s: dict) -> pd.DataFrame:
    m = s["summary"]
    rows = [("타일 픽셀 최대 절대차", c, v, "0", v == 0) for c, v in m["tiles_max_diff"].items()]
    for c, v in m["values"].items():
        for mode in (0, 2):
            x = v[f"max_abs_diff_m{mode}"]
            rows.append((f"값 |새 추론 − OOF| 최대, mode {mode}", SETS[c], f"{x:.1e}", "1e-3 이하", x <= 1e-3))
        rows.append(("등급이 바뀐 슬라이드", SETS[c], v["n_grade_changed"], "0", v["n_grade_changed"] == 0))
    for c, v in m["cli"].items():
        rows.append((f"제출 절차 값 차이 최대 ({v['shards']}조각)", f"{SETS[c]} + final_2", f"{v['max_abs_diff_vs_step2']:.1e}",
                     "1e-3 이하", v["max_abs_diff_vs_step2"] <= 1e-3))
        rows.append(("제출 절차 등급 차이", f"{SETS[c]} + final_2", v["n_grade_diff_vs_step2"], "0", v["n_grade_diff_vs_step2"] == 0))
    return pd.DataFrame(rows, columns=["확인", "대상", "결과", "기준", "통과"])


def show_mosaics(s: dict, plt, i: int = 0):
    r = s["sample"].iloc[i]
    img = k.read_level1(ROOT / "data" / "train_images" / f"{r.image_id}.tiff")
    ref = {"Model 1 mode 0": open_cache(ROOT / "data/cache", 0)[r.row],
           "Model 1 mode 2": read_png_rgb(ROOT / f"data/tiles/mode2/{r.image_id}.png"),
           "Model 2 mode 0": open_cache_m2(ROOT / "data/cache", 0)[r.row],
           "Model 2 mode 2": open_cache_m2(ROOT / "data/cache", 2)[r.row]}
    new = [k.mosaic_m1(img, 0), k.mosaic_m1(img, 2), k.mosaic_m2(img, 0), k.mosaic_m2(img, 2)]
    fig, ax = plt.subplots(2, 4, figsize=(15, 8))
    for j, (name, old) in enumerate(ref.items()):
        ax[0, j].imshow(shrink(new[j], 384)[0]); ax[0, j].set_title(f"{name}\n새 추론 코드 (TIFF에서 바로)", fontsize=9)
        d = int(np.abs(new[j].astype(int) - old.astype(int)).max())
        ax[1, j].imshow(shrink(np.asarray(old), 384)[0]); ax[1, j].set_title(f"학습에 쓴 캐시·PNG (최대 절대차 {d})", fontsize=9)
    for a in ax.flat:
        a.axis("off")
    fig.suptitle(f"{r.image_id[:8]} ({r.provider}, ISUP {r.isup})", fontsize=10)
    plt.tight_layout(); plt.show()


def plot_values(s: dict, axes):
    for a, (c, d) in zip(axes, s["values"].groupby("set")):
        a.plot([0, 5], [0, 5], color="k", lw=0.8)
        a.plot(d.oof_m0, d.new_m0, "o", ms=4, color=COL[c], alpha=0.7, label="mode 0")
        a.plot(d.oof_m2, d.new_m2, "x", ms=5, color=COL[c], alpha=0.7, label="mode 2")
        a.set_title(f"{SETS[c]}: {len(d)}장, 최대 차이 {max((d.new_m0 - d.oof_m0).abs().max(), (d.new_m2 - d.oof_m2).abs().max()):.1e}")
        a.set_xlabel("기존 OOF 값"); a.set_ylabel("새 추론 값"); a.legend(fontsize=8)


def shard_diff(s: dict) -> pd.DataFrame:
    """Per slide of the two-shard (a) run: largest |CLI value - 100-slide run value|, by position in the shard."""
    raw = s["raw"].set_index("image_id")
    rec = []
    for i in (0, 1):
        c = pd.read_csv(OUT / f"cli_raw_c1_{i}of2.csv").set_index("image_id")
        d = (c - raw.loc[c.index, c.columns]).abs()
        rec += [{"shard": i, "pos": j, "diff_m1": v1, "diff_m2": v2} for j, (v1, v2) in enumerate(zip(
            d[[x for x in d if x.startswith("c1")]].max(axis=1), d[[x for x in d if x.startswith("f2")]].max(axis=1)))]
    return pd.DataFrame(rec)


def plot_shard(d: pd.DataFrame, ax):
    for i, g in d.groupby("shard"):
        ax.plot(g.pos, g.diff_m1, "o", ms=4, label=f"조각 {i} Model 1")
        ax.plot(g.pos, g.diff_m2, "x", ms=4, label=f"조각 {i} Model 2")
    ax.axhline(1e-3, color="r", lw=0.8, ls="--", label="통과 기준 1e-3")
    ax.set_xlabel("조각 안에서의 순서 (50장, 배치 4)"); ax.set_ylabel("값의 최대 절대차"); ax.legend(fontsize=8)
    ax.set_title("두 조각으로 나눠 돌렸을 때의 값 차이")


def plot_time(s: dict, ax):
    m = s["summary"]
    v = [m["cli"]["c1"]["seconds"] / m["n"], m["cli"]["c0"]["seconds"] / m["n"], m["all15_seconds"] / m["n"]]
    bars = ax.barh(["(a) 모델 8개", "(b) 모델 8개", "검증용 모델 15개"][::-1], v[::-1], color=["#888888", "#4C72B0", "#4C72B0"])
    ax.bar_label(bars, fmt="%.2f초"); ax.set_xlabel("5090에서 1장에 걸린 시간 (TTA 12 × 2 mode, 타일 만들기와 모델 읽기 포함)")
    ax.set_title("로컬 추론 시간")
