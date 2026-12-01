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


# ---------------------------------------------------------------- 17-slide Kaggle test run (notebook 16)
def load17():
    from panda_repro import kaggle_test17 as t17
    d = ROOT / "outputs" / "kaggle_test17"
    return {"r": t17.load(d), "values": pd.read_csv(d / "values.csv"), "times": pd.read_csv(d / "times.csv"), "t17": t17}


def env_table(s: dict) -> pd.DataFrame:
    e = s["r"]["timing"]
    return pd.DataFrame([("Python", e["python"], "-"), ("GPU", ", ".join(g for g in e["gpu"] if g) + " (1장만 사용)", "-")]
                        + [(p, e["env_before"][p] or "없음", e["env_after"][p]) for p in e["env_after"]],
                        columns=["항목", "Kaggle 처음", "설치 뒤"])


def times_view(s: dict) -> pd.DataFrame:
    return s["times"].rename(columns={"submission": "제출", "total_s_17": "17장 전체(초)", "s_per_slide": "초/장", "fixed_s": "한 번만 드는 시간(초)",
                                      "h_1000": "1,000장 예상(시간)", "h_1000_upper": "1,000장 상한(시간, 17장 전체÷17)",
                                      "slides_in_limit": "6시간에 가능한 장수"}).round(2)


def values_view(s: dict) -> pd.DataFrame:
    return s["values"].rename(columns={"submission": "제출", "n": "장수", "max_diff_model1": "Model 1 원값 차 최대", "max_diff_final2": "final_2 원값 차 최대",
                                       "max_diff_combined": "결합값 차 최대", "n_grade_diff": "등급이 다른 장",
                                       "min_dist_to_rounding": "반올림 경계까지 최소 거리"}).round(5)


def plot17(s: dict, axes):
    for a, m in zip(axes, ("c1", "c0")):
        d = s["t17"].slide_diff(s["r"], m)
        a.plot([0, 5], [0, 5], color="k", lw=0.8); a.plot(d.local, d.kaggle, "o", color=C_M[m], ms=6)
        a.set_xlabel("로컬 5090의 결합값"); a.set_ylabel("Kaggle T4의 결합값"); a.set_title(SETS17[m])


def plot17_time(s: dict, ax):
    t = s["times"]
    y = np.arange(len(t))[::-1]
    ax.barh(y + 0.2, t.h_1000, 0.38, color="#4C72B0", label="예상 (초/장 × 1,000 + 한 번만 드는 시간)")
    ax.barh(y - 0.2, t.h_1000_upper, 0.38, color="#AAB8D4", label="상한 (17장 전체 ÷ 17 × 1,000)")
    ax.axvline(6, color="r", ls="--", lw=1, label="6시간 (대회 페이지 기준, 오래된 정보)")
    for yy, v in list(zip(y + 0.2, t.h_1000)) + list(zip(y - 0.2, t.h_1000_upper)):
        ax.text(v + 0.05, yy, f"{v:.2f}", va="center", fontsize=9)
    ax.set_yticks(y, t.submission); ax.set_xlabel("1,000장 예상 시간 (시간, T4 1장만 사용)"); ax.legend(fontsize=8); ax.set_xlim(0, 7)
    ax.set_title("1,000장 예상 시간")


C_M = {"c1": "#4C72B0", "c0": "#DD8452"}
SETS17 = {"c1": "(a) C1 + final_2", "c0": "(b) C0 + final_2"}


# ---------------------------------------------------------------- submission notebooks, sample run (notebook 17)
def load_submit():
    from panda_repro import kaggle_test17 as t17
    r = t17.load(ROOT / "outputs" / "kaggle_test17")
    return {"table": t17.submission_table(ROOT), "a": pd.read_csv(ROOT / "outputs/kaggle_submit/a_v1/submission.csv"),
            "b": pd.read_csv(ROOT / "outputs/kaggle_submit/b_v1/submission.csv"), "va": t17.slide_diff(r, "c1"), "vb": t17.slide_diff(r, "c0")}


def submit_view(s: dict) -> pd.DataFrame:
    return s["table"].rename(columns={"submission": "제출", "exit": "종료 코드", "infer_s": "추론 시간(초)", "slides": "장수", "s_per_slide": "초/장",
                                      "is_test": "테스트 이미지 사용", "submission_ok": "submission.csv 검사", "rows": "행 수",
                                      "raw_same_as_test17": "원값이 시험 실행과 같음", "grades_same_as_test17": "등급이 시험 실행과 같음",
                                      "h_1000": "1,000장 예상(시간)", "h_1000_upper": "1,000장 상한(시간)"}).round(2).set_index("제출").T


def grade_view(s: dict) -> pd.DataFrame:
    return s["a"].rename(columns={"isup_grade": "(a) 등급"}).merge(s["b"].rename(columns={"isup_grade": "(b) 등급"}), on="image_id").assign(
        a값=s["va"].kaggle.round(4).values, b값=s["vb"].kaggle.round(4).values)


def plot_submit_time(s: dict, ax):
    t = s["table"]
    x = np.arange(len(t))
    ax.bar(x - 0.2, t.h_1000, 0.38, color="#4C72B0", label="예상"); ax.bar(x + 0.2, t.h_1000_upper, 0.38, color="#AAB8D4", label="상한")
    for i in x:
        ax.text(i - 0.2, t.h_1000[i] + 0.05, f"{t.h_1000[i]:.2f}", ha="center", fontsize=9)
        ax.text(i + 0.2, t.h_1000_upper[i] + 0.05, f"{t.h_1000_upper[i]:.2f}", ha="center", fontsize=9)
    ax.axhline(6, color="r", ls="--", lw=1, label="6시간 (오래된 페이지 기준)")
    ax.set_xticks(x, t.submission); ax.set_ylabel("1,000장 시간 (T4 1장)"); ax.set_ylim(0, 7); ax.legend(fontsize=8)


def plot_a_b(s: dict, ax):
    ax.plot([0, 5], [0, 5], color="k", lw=0.8); ax.plot(s["va"].kaggle, s["vb"].kaggle, "o", color="#4C72B0", ms=6)
    for v in (0.5, 1.5, 2.5, 3.5, 4.5):
        ax.axvline(v, color="#ccc", lw=0.7); ax.axhline(v, color="#ccc", lw=0.7)
    ax.set_xlabel("(a) 결합값"); ax.set_ylabel("(b) 결합값"); ax.set_title("17장에서 (a)와 (b)의 값 (회색 선: 등급 경계)")


# ---------------------------------------------------------------- Kaggle scores (notebook 18)
def load_scores():
    d = ROOT / "outputs"
    return {"scores": pd.read_csv(d / "kaggle_submit/scores.csv"), "table": pd.read_csv(d / "kaggle_submit/score_table.csv"),
            "oof": pd.read_csv(d / "ensemble/qwk_table.csv"), "diff": pd.read_csv(d / "ensemble/diff_table.csv")}


def score_view(s: dict) -> pd.DataFrame:
    t = s["table"].rename(columns={"name": "구성", "public": "public", "private": "private", "public_minus_ref": "public − 기준",
                                   "private_minus_ref": "private − 기준"})
    t = t.set_index("구성").map(lambda v: "–" if pd.isna(v) else f"{v:.5f}")
    t.iloc[0, :2] = [x[:5] for x in t.iloc[0, :2]]  # the reference has 3 decimals only
    return t


def submitted_view(s: dict) -> pd.DataFrame:
    return s["scores"][["ref", "name", "submitted_utc", "status"]].rename(
        columns={"ref": "제출 번호", "name": "구성", "submitted_utc": "제출 시각 (UTC)", "status": "상태"})


def oof_vs_kaggle(s: dict) -> pd.DataFrame:
    o = s["oof"][s["oof"].provider == "전체"].set_index("key")
    k = s["scores"]
    d = _ab_diff(s)
    rows = [(n, o.qwk[key], k.public[i], k.private[i]) for i, (key, n) in enumerate((("A", "(a)"), ("B", "(b)")))]
    rows.append(("(a) − (b)", d["diff"], k.public[0] - k.public[1], k.private[0] - k.private[1]))
    return pd.DataFrame(rows, columns=["구성", "OOF (10,615장)", "Kaggle public", "Kaggle private"]).round(4)


def _ab_diff(s: dict):
    d = s["diff"]
    return d[(d.provider == "전체") & d.a.str.startswith("(a)") & d.b.str.startswith("(b)")].iloc[0]


def plot_scores(s: dict, axes):
    t = s["table"].iloc[:3]
    for a, c in zip(axes, ("public", "private")):
        bars = a.bar(["비교 기준", "(a)", "(b)"], t[c], color=["#888888", C_M["c1"], C_M["c0"]], width=0.6)
        a.bar_label(bars, labels=[f"{t[c][0]:.3f}"] + [f"{v:.5f}" for v in t[c][1:]], fontsize=9)
        a.axhline(t[c][0], color="#888888", ls="--", lw=0.9)
        a.set_ylim(0.88, 0.95); a.set_ylabel("QWK (축이 0.88부터 시작)"); a.set_title(f"Kaggle {c}")


def plot_ab_diff(s: dict, ax):
    d, k = _ab_diff(s), s["scores"]
    y = [2, 1, 0]
    v = [d["diff"], k.public[0] - k.public[1], k.private[0] - k.private[1]]
    ax.axvline(0, color="k", lw=0.8)
    ax.errorbar(v[0], y[0], xerr=[[v[0] - d.ci_lo], [d.ci_hi - v[0]]], fmt="o", color="#4C72B0", capsize=4, label="OOF, 95% 부트스트랩 구간")
    ax.plot(v[1:], y[1:], "D", color="#DD8452", label="Kaggle (점수만, 구간 없음)")
    for vv, yy in zip(v, y):
        ax.text(vv, yy + 0.15, f"{vv:+.4f}", ha="center", fontsize=9)
    ax.set_yticks(y, ["OOF 10,615장", "Kaggle public", "Kaggle private"]); ax.set_ylim(-0.5, 2.6); ax.set_xlim(-0.008, 0.008)
    ax.set_xlabel("(a) − (b) QWK 차이 (0보다 크면 (a)가 높음)"); ax.legend(fontsize=8, loc="lower left"); ax.set_title("(a)와 (b)의 차이")
