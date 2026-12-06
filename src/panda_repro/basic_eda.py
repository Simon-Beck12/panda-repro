"""Notebook 28: basic EDA of the PANDA training table and per-slide features, read-only.

Reads data/train.csv, data/test.csv, data/sample_submission.csv and the per-slide lists made in steps 1-2
(slide_features.csv, tiles/manifest.csv, cache/tissue_m2.csv, folds.csv, exclude/low_tissue/pen_suspect.csv)
plus outputs/mask_eda/mask_stats.csv (notebook 22). The only thing read from the TIFFs is the file size
(os.stat, no pixel read). No training, no GPU work.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from panda_repro.timeline_summary import GRID, INK, INK2, PAL

PROV = ["karolinska", "radboud"]
PROV_COL = {"karolinska": PAL[0], "radboud": PAL[1]}
ISUP = list(range(6))

# ISUP rule from the competition description (Gleason major + minor -> ISUP)
GLEASON_TO_ISUP = {"0+0": 0, "negative": 0, "3+3": 1, "3+4": 2, "4+3": 3,
                   "4+4": 4, "3+5": 4, "5+3": 4, "4+5": 5, "5+4": 5, "5+5": 5}

# numeric per-slide features: column -> (Korean label, source, meaning)
NUM = {
    "file_mb": ("TIFF 파일 크기 (MB)", "os.stat", "원본 TIFF 파일 크기"),
    "l1_h": ("level 1 높이 (px)", "tiles/manifest.csv", "level 1(가운데 해상도) 이미지 높이"),
    "l1_w": ("level 1 너비 (px)", "tiles/manifest.csv", "level 1 이미지 너비"),
    "l1_mpx": ("level 1 면적 (백만 px)", "계산", "l1_h × l1_w / 10⁶"),
    "aspect": ("가로/세로 비", "계산", "l1_w / l1_h. 1보다 작으면 세로로 긺"),
    "fg_frac": ("조직 비율 (level 2)", "slide_features.csv", "level 2 썸네일에서 배경(세 채널 모두 ≥ 220)이 아닌 픽셀 비율"),
    "ink_blue": ("파랑 잉크 비율", "slide_features.csv", "조직 픽셀 중 파랑 잉크로 보이는 비율"),
    "ink_green": ("초록 잉크 비율", "slide_features.csv", "조직 픽셀 중 초록 잉크로 보이는 비율"),
    "ink_black": ("검정 잉크 비율", "slide_features.csv", "조직 픽셀 중 검정으로 보이는 비율"),
    "tiles_m1": ("조직 타일 수 (256 px)", "tiles/manifest.csv",
                 "Model 1 격자(level 1, 256 px, mode 0)에서 평균 픽셀 < 240인 칸 수. 36장 미만이면 모자이크에 빈 칸"),
    "tiles_m2": ("조직 타일 수 (192 px)", "cache/tissue_m2.csv",
                 "Model 2 격자(level 1, 192 px, mode 0)에서 평균 픽셀 < 240인 칸 수. 64장 미만이면 빈 칸"),
    "mask_tissue_px": ("마스크 조직 픽셀 수", "mask_stats.csv", "마스크 level 2에서 0(배경)이 아닌 픽셀 수"),
    "cancer_frac": ("마스크 암 비율", "mask_stats.csv",
                    "마스크 조직 중 암 픽셀 비율 (radboud 패턴 3·4·5, karolinska 값 2)"),
}
# features plotted on a log axis (long right tail)
LOG = {"file_mb", "l1_mpx", "ink_blue", "ink_green", "ink_black", "mask_tissue_px"}
# features shown in the histogram / by-ISUP figures
SHOW = ["file_mb", "l1_mpx", "aspect", "fg_frac", "tiles_m1", "tiles_m2", "ink_green", "mask_tissue_px", "cancer_frac"]


# ---------------------------------------------------------------- loading

def _read(root: Path, rel: str, **kw) -> pd.DataFrame:
    p = root / rel
    if not p.exists():
        raise FileNotFoundError(f"missing input: {rel}")
    return pd.read_csv(p, **kw)


def file_sizes(root: Path, ids) -> pd.Series:
    d = root / "data" / "train_images"
    return pd.Series([os.stat(d / f"{i}.tiff").st_size / 1e6 for i in ids], index=list(ids))


def load(root) -> dict:
    root = Path(root)
    train = _read(root, "data/train.csv")
    test = _read(root, "data/test.csv")
    sub = _read(root, "data/sample_submission.csv")
    feat = _read(root, "data/slide_features.csv", keep_default_na=False)
    man = _read(root, "data/tiles/manifest.csv", keep_default_na=False)
    m2 = _read(root, "data/cache/tissue_m2.csv")
    folds = _read(root, "data/folds.csv")
    ex = _read(root, "data/exclude.csv")
    low = _read(root, "data/low_tissue.csv")
    pen = _read(root, "data/pen_suspect.csv")
    mask = _read(root, "outputs/mask_eda/mask_stats.csv")

    s = train.copy()
    s["primary"] = s.gleason_score.str.split("+").str[0].where(s.gleason_score != "negative", "0")
    s["secondary"] = s.gleason_score.str.split("+").str[1].where(s.gleason_score != "negative", "0")
    s["isup_rule"] = s.gleason_score.map(GLEASON_TO_ISUP)
    s = s.merge(feat[["image_id", "fg_frac", "ink_blue", "ink_green", "ink_black"]], on="image_id", how="left")
    s = s.merge(man[["image_id", "level_h", "level_w", "n_info240_mode0"]]
                .rename(columns={"level_h": "l1_h", "level_w": "l1_w", "n_info240_mode0": "tiles_m1"}),
                on="image_id", how="left")
    s = s.merge(m2[["image_id", "n_info240_mode0"]].rename(columns={"n_info240_mode0": "tiles_m2"}),
                on="image_id", how="left")
    s = s.merge(mask[["image_id", "has_mask", "tissue_px", "cancer_frac"]]
                .rename(columns={"tissue_px": "mask_tissue_px"}), on="image_id", how="left")
    s = s.merge(folds[["image_id", "fold", "group"]], on="image_id", how="left")
    s["file_mb"] = file_sizes(root, s.image_id).values
    s["l1_mpx"] = s.l1_h * s.l1_w / 1e6
    s["aspect"] = s.l1_w / s.l1_h
    s["excluded"] = s.image_id.isin(ex.image_id)
    s["low_tissue"] = s.image_id.isin(low.image_id)
    s["pen_color"] = s.image_id.map(pen.set_index("image_id").pen_color).fillna("없음")
    gsize = s.group.map(s.group.value_counts())
    s["dup_group"] = np.where(gsize > 1, "2장 이상 그룹", "혼자")
    if len(s) != len(train) or s.image_id.duplicated().any():
        raise ValueError("merge changed the row count")
    return {"slides": s, "train": train, "test": test, "sub": sub}


# ---------------------------------------------------------------- tables

def file_overview(d) -> pd.DataFrame:
    rows = []
    for name, df, note in [("train.csv", d["train"], "학습 슬라이드 라벨"),
                           ("test.csv", d["test"], "공개 테스트 목록 (실제 테스트는 Kaggle 서버에만 있음)"),
                           ("sample_submission.csv", d["sub"], "제출 형식 예시")]:
        rows.append((name, len(df), ", ".join(df.columns), note))
    return pd.DataFrame(rows, columns=["파일", "행 수", "열", "내용"])


def column_overview(train: pd.DataFrame) -> pd.DataFrame:
    meaning = {"image_id": "슬라이드 ID (TIFF 파일 이름)", "data_provider": "슬라이드를 만든 센터",
               "isup_grade": "예측 대상 라벨. ISUP 등급 0~5", "gleason_score": "Gleason 점수 (주 패턴 + 부 패턴)"}
    rows = []
    for c in train.columns:
        v = train[c]
        rows.append({"열": c, "자료형": str(v.dtype), "결측": int(v.isna().sum()),
                     "고유값 수": int(v.nunique()), "중복 행": int(v.duplicated().sum()) if c == "image_id" else None,
                     "예시": str(v.iloc[0]), "뜻": meaning.get(c, "")})
    return pd.DataFrame(rows)


def feature_dictionary(s: pd.DataFrame) -> pd.DataFrame:
    rows = [(c, lab, src, mean, int(s[c].isna().sum())) for c, (lab, src, mean) in NUM.items()]
    return pd.DataFrame(rows, columns=["피처", "이름", "출처", "뜻", "결측"])


def value_counts_table(s: pd.DataFrame, col: str, order=None) -> pd.DataFrame:
    """Counts and percent overall and per provider."""
    t = pd.crosstab(s[col], s.data_provider)
    t["전체"] = t.sum(axis=1)
    if order is not None:
        t = t.reindex([o for o in order if o in t.index])
    else:
        t = t.sort_values("전체", ascending=False)
    pct = t / t.sum() * 100
    out = pd.DataFrame(index=t.index)
    for c in ["전체"] + PROV:
        out[f"{c} 장"] = t[c]
        out[f"{c} %"] = pct[c].round(1)
    out.index.name = col
    return out


def numeric_stats(s: pd.DataFrame, cols=None, by=None) -> pd.DataFrame:
    """describe() + skew + zero share; one row per feature (and provider when by='data_provider')."""
    cols = cols or list(NUM)
    groups = [("전체", s)] if by is None else list(s.groupby(by))
    rows = []
    for g, sub in groups:
        for c in cols:
            v = sub[c].dropna()
            rows.append({"피처": c, **({} if by is None else {by: g}), "개수": len(v), "평균": v.mean(),
                         "표준편차": v.std(), "최소": v.min(), "25%": v.quantile(.25), "중앙값": v.median(),
                         "75%": v.quantile(.75), "최대": v.max(), "왜도": v.skew(), "0 비율": (v == 0).mean()})
    return pd.DataFrame(rows)


def label_rule_check(s: pd.DataFrame) -> pd.DataFrame:
    """Slides whose isup_grade differs from the Gleason -> ISUP rule."""
    bad = s[s.isup_grade != s.isup_rule]
    return bad[["image_id", "data_provider", "gleason_score", "isup_grade", "isup_rule"]].rename(
        columns={"isup_rule": "규칙상 ISUP"}).reset_index(drop=True)


def notation_table(s: pd.DataFrame) -> pd.DataFrame:
    """How ISUP 0 is written in each center."""
    z = s[s.isup_grade == 0]
    return pd.crosstab(z.data_provider, z.gleason_score).rename_axis(index="센터", columns="ISUP 0의 gleason_score 표기")


def flag_table(s: pd.DataFrame) -> pd.DataFrame:
    """Boolean / small categorical columns per provider."""
    rows = []
    for col, lab in [("has_mask", "마스크 있음"), ("excluded", "학습 제외"), ("low_tissue", "조직 적음 목록"),
                     ("dup_group", "중복 그룹 소속")]:
        val = True if col != "dup_group" else "2장 이상 그룹"
        rows.append({"항목": lab, **{f"{p} 장": int((s if p == "전체" else s[s.data_provider == p])[col].eq(val).sum())
                                    for p in ["전체"] + PROV}})
    pen = s[s.pen_color != "없음"]
    rows.append({"항목": "펜 의심", **{f"{p} 장": int(len(pen if p == "전체" else pen[pen.data_provider == p]))
                                   for p in ["전체"] + PROV}})
    t = pd.DataFrame(rows)
    n = {"전체": len(s), **s.data_provider.value_counts().to_dict()}
    for p in ["전체"] + PROV:
        t[f"{p} %"] = (t[f"{p} 장"] / n[p] * 100).round(2)
    return t[["항목"] + [f"{p} {u}" for p in ["전체"] + PROV for u in ("장", "%")]]


def missing_mask_table(s: pd.DataFrame) -> pd.DataFrame:
    m = s[~s.has_mask.astype(bool)]
    return pd.crosstab(m.data_provider, m.isup_grade).reindex(columns=ISUP, fill_value=0) \
        .rename_axis(index="마스크 없는 슬라이드", columns="ISUP")


def median_by_isup(s: pd.DataFrame, cols=None) -> pd.DataFrame:
    cols = cols or SHOW
    t = s.groupby(["data_provider", "isup_grade"])[cols].median().round(3)
    return t.rename_axis(index=["센터", "ISUP"])


def spearman_with_isup(s: pd.DataFrame, cols=None) -> pd.DataFrame:
    """Spearman correlation of each numeric feature with ISUP, overall and per provider."""
    cols = cols or list(NUM)
    out = {}
    for p in ["전체"] + PROV:
        sub = s if p == "전체" else s[s.data_provider == p]
        out[p] = [sub[[c, "isup_grade"]].dropna().corr(method="spearman").iloc[0, 1] for c in cols]
    return pd.DataFrame(out, index=cols).rename_axis("피처")


def provider_gap(s: pd.DataFrame, cols=None) -> pd.DataFrame:
    """Median per provider and the ratio radboud / karolinska."""
    cols = cols or list(NUM)
    med = s.groupby("data_provider")[cols].median().T
    med["radboud / karolinska"] = (med.radboud / med.karolinska).replace([np.inf, -np.inf], np.nan)
    return med.rename_axis("피처")


# ---------------------------------------------------------------- figures

def _style(ax, grid_axis="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelcolor=INK)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, lw=0.8)
        ax.set_axisbelow(True)


def plot_value_counts(s, axes):
    """Three bar charts: provider, ISUP, Gleason (overall counts, direct labels)."""
    specs = [("data_provider", PROV, "센터"), ("isup_grade", ISUP, "ISUP 등급"),
             ("gleason_score", None, "Gleason 점수")]
    for ax, (col, order, title) in zip(axes, specs):
        vc = s[col].value_counts()
        vc = vc.reindex(order) if order is not None else vc
        x = np.arange(len(vc))
        colors = [PROV_COL[k] for k in vc.index] if col == "data_provider" else [PAL[0]] * len(vc)
        ax.bar(x, vc.values, color=colors, width=0.7, edgecolor="white", linewidth=2)
        for xi, v in zip(x, vc.values):
            ax.text(xi, v, f"{v:,}", ha="center", va="bottom", fontsize=9, color=INK)
        ax.set_xticks(x, [str(i) for i in vc.index], rotation=0 if len(vc) < 8 else 45)
        ax.set_title(title, color=INK, loc="left")
        ax.set_ylabel("슬라이드 수")
        ax.set_ylim(0, vc.max() * 1.12)
        _style(ax)


def plot_isup_by_provider(s, axes):
    """Left: counts side by side. Right: share within each provider."""
    ct = pd.crosstab(s.isup_grade, s.data_provider).reindex(index=ISUP, columns=PROV)
    x = np.arange(6)
    w = 0.38
    for i, p in enumerate(PROV):
        axes[0].bar(x + (i - 0.5) * w, ct[p], width=w, color=PROV_COL[p], label=p, edgecolor="white", linewidth=2)
    axes[0].set_xticks(x, ISUP)
    axes[0].set_xlabel("ISUP 등급")
    axes[0].set_ylabel("슬라이드 수")
    axes[0].set_title("센터별 장수", loc="left", color=INK)
    axes[0].legend(frameon=False)
    _style(axes[0])
    pct = ct / ct.sum() * 100
    for p in PROV:
        axes[1].plot(x, pct[p], marker="o", ms=8, lw=2, color=PROV_COL[p], label=p)
        other = pct[[q for q in PROV if q != p][0]]
        for xi, v, o in zip(x, pct[p], other):
            up = v >= o  # higher point gets its label above, lower point below
            axes[1].text(xi, v + (1.0 if up else -1.2), f"{v:.1f}", ha="center", va="bottom" if up else "top",
                         fontsize=8.5, color=INK)
    axes[1].set_xticks(x, ISUP)
    axes[1].set_xlabel("ISUP 등급")
    axes[1].set_ylabel("센터 안 비율 (%)")
    axes[1].set_ylim(0, pct.values.max() * 1.15)
    axes[1].set_title("센터 안 비율", loc="left", color=INK)
    axes[1].legend(frameon=False)
    _style(axes[1])


def plot_gleason_isup(s, axes):
    """Gleason score x ISUP count heatmaps, one per provider; off-rule cells outlined."""
    import matplotlib.colors as mcolors
    order = ["negative", "0+0", "3+3", "3+4", "4+3", "4+4", "3+5", "5+3", "4+5", "5+4", "5+5"]
    cmap = mcolors.LinearSegmentedColormap.from_list("b", ["#ffffff", "#cfe3fa", PAL[0], "#0b3d7a"])
    for ax, p in zip(axes, PROV):
        sub = s[s.data_provider == p]
        ct = pd.crosstab(sub.gleason_score, sub.isup_grade).reindex(index=order, columns=ISUP, fill_value=0)
        ax.imshow(np.log1p(ct.values), cmap=cmap, aspect="auto", vmin=0, vmax=np.log1p(2000))
        for i, g in enumerate(order):
            for j in ISUP:
                v = ct.iloc[i, j]
                if v:
                    dark = np.log1p(v) > np.log1p(2000) * 0.6
                    ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=8.5,
                            color="white" if dark else INK)
                    if GLEASON_TO_ISUP[g] != j:
                        ax.add_patch(__import__("matplotlib.patches", fromlist=["Rectangle"]).Rectangle(
                            (j - .5, i - .5), 1, 1, fill=False, ec=PAL[7], lw=2.5))
        ax.set_xticks(ISUP, ISUP)
        ax.set_yticks(range(len(order)), order)
        ax.set_xlabel("isup_grade")
        ax.set_title(p, loc="left", color=INK)
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[0].set_ylabel("gleason_score")


def plot_hists(s, axes, cols=None, bins=40):
    """Overlaid per-provider histograms (density), one feature per panel; log x for long tails."""
    cols = cols or SHOW
    for ax, c in zip(axes, cols):
        v = s[[c, "data_provider"]].dropna()
        x = v[c]
        if c in LOG:
            pos = x[x > 0]
            edges = np.logspace(np.log10(pos.min()), np.log10(pos.max()), bins)
            ax.set_xscale("log")
        else:
            edges = np.linspace(x.min(), x.max(), bins)
        for p in PROV:
            xp = v.loc[v.data_provider == p, c]
            if c in LOG:
                xp = xp[xp > 0]
            ax.hist(xp, bins=edges, density=True, histtype="step", lw=2, color=PROV_COL[p], label=p)
            ax.axvline(xp.median(), color=PROV_COL[p], lw=1, ls="--")
        n0 = int((x == 0).sum()) if c in LOG else 0
        ax.set_title(NUM[c][0] + (f"  (0 값 {n0:,}장 제외)" if n0 else ""), loc="left", fontsize=10, color=INK)
        ax.set_yticks([])
        _style(ax, grid_axis=None)
    axes[0].legend(frameon=False, fontsize=9)


def plot_by_isup(s, axes, cols=None):
    """Median and IQR per ISUP, one line per provider."""
    cols = cols or SHOW
    for ax, c in zip(axes, cols):
        for k, p in enumerate(PROV):
            sub = s[s.data_provider == p].groupby("isup_grade")[c]
            med, q1, q3 = sub.median(), sub.quantile(.25), sub.quantile(.75)
            x = med.index.values + (k - 0.5) * 0.15
            ax.vlines(x, q1.values, q3.values, color=PROV_COL[p], lw=2, alpha=0.6)
            ax.plot(x, med.values, marker="o", ms=7, lw=2, color=PROV_COL[p], label=p)
        if c in {"ink_blue", "ink_green", "ink_black"}:  # medians span decades; other features stay linear
            ax.set_yscale("log")
        ax.set_xticks(ISUP, ISUP)
        ax.set_title(NUM[c][0], loc="left", fontsize=10, color=INK)
        _style(ax)
    axes[0].legend(frameon=False, fontsize=9)


def plot_spearman(rho: pd.DataFrame, ax):
    """Diverging heatmap of Spearman rho with ISUP (features x {전체, karolinska, radboud})."""
    import matplotlib.colors as mcolors
    cmap = mcolors.LinearSegmentedColormap.from_list("d", [PAL[0], "#f0f0f0", PAL[7]])
    v = rho.values
    ax.imshow(v, cmap=cmap, vmin=-0.8, vmax=0.8, aspect="auto")
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            ax.text(j, i, f"{v[i, j]:+.2f}".replace("-", "−"), ha="center", va="center", fontsize=9,
                    color="white" if abs(v[i, j]) > 0.7 else INK)
    ax.set_xticks(range(v.shape[1]), rho.columns)
    ax.set_yticks(range(v.shape[0]), [f"{NUM[c][0]}" for c in rho.index])
    ax.xaxis.tick_top()
    for sp in ax.spines.values():
        sp.set_visible(False)


def plot_shape(s, ax, seed=0, n=3000):
    """level 1 width vs height per provider (random subsample for readability)."""
    sub = s.sample(n=min(n, len(s)), random_state=seed)
    for p in PROV:
        q = sub[sub.data_provider == p]
        ax.scatter(q.l1_w, q.l1_h, s=10, alpha=0.45, color=PROV_COL[p], label=p, edgecolors="none")
    ax.set_xlabel("level 1 너비 (px)")
    ax.set_ylabel("level 1 높이 (px)")
    ax.legend(frameon=False, markerscale=2)
    _style(ax, grid_axis="both")


def plot_fold_balance(s, axes):
    """ISUP share per fold, one panel per provider (stacked 100% bars)."""
    import matplotlib.cm as cm
    cols = [cm.Blues(x) for x in np.linspace(0.25, 0.95, 6)]
    for ax, p in zip(axes, PROV):
        sub = s[s.data_provider == p]
        ct = pd.crosstab(sub.fold, sub.isup_grade).reindex(columns=ISUP, fill_value=0)
        pct = ct.div(ct.sum(axis=1), axis=0) * 100
        left = np.zeros(len(pct))
        for g in ISUP:
            ax.barh(pct.index, pct[g], left=left, color=cols[g], edgecolor="white", linewidth=2,
                    label=f"ISUP {g}")
            left += pct[g].values
        ax.set_yticks(pct.index, [f"fold {f} ({n:,})" for f, n in ct.sum(axis=1).items()])
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel("fold 안 비율 (%)")
        ax.set_title(p, loc="left", color=INK)
        _style(ax, grid_axis=None)
    axes[1].legend(frameon=False, ncol=6, loc="upper center", bbox_to_anchor=(0, -0.22), fontsize=9)


# ---------------------------------------------------------------- key numbers and text

def key_numbers(d) -> dict:
    s = d["slides"]
    vc = s.data_provider.value_counts()
    isup_pct = pd.crosstab(s.isup_grade, s.data_provider, normalize="columns") * 100
    bad = label_rule_check(s)
    rho = spearman_with_isup(s)
    gap = provider_gap(s)
    return {
        "n": len(s), "n_k": int(vc["karolinska"]), "n_r": int(vc["radboud"]),
        "missing": int(d["train"].isna().sum().sum()), "dup_id": int(d["train"].image_id.duplicated().sum()),
        "k_low": float(isup_pct.loc[[0, 1], "karolinska"].sum()), "r_low": float(isup_pct.loc[[0, 1], "radboud"].sum()),
        "k_high": float(isup_pct.loc[[4, 5], "karolinska"].sum()), "r_high": float(isup_pct.loc[[4, 5], "radboud"].sum()),
        "n_rule_bad": len(bad), "bad": bad,
        "no_mask": int((~s.has_mask.astype(bool)).sum()),
        "no_mask_r": int((~s[s.data_provider == "radboud"].has_mask.astype(bool)).sum()),
        "rho": rho, "gap": gap,
        "mb_med": s.groupby("data_provider").file_mb.median(),
    }


def conclusion_md(d) -> str:
    k = key_numbers(d)
    rho = k["rho"]
    top = rho["전체"].drop("cancer_frac").abs().sort_values(ascending=False)
    t1 = top.index[0]
    b = k["bad"].iloc[0] if k["n_rule_bad"] else None
    bad_txt = (f"규칙과 다른 라벨은 {k['n_rule_bad']}장이다({b.data_provider} `{b.image_id[:8]}`, "
               f"gleason {b.gleason_score}인데 ISUP {b.isup_grade}, 규칙상 {b['규칙상 ISUP']}).") if b is not None \
        else "Gleason → ISUP 규칙과 다른 라벨은 없다."
    gap = k["gap"]
    lines = [
        f"- 학습 표는 **{k['n']:,}장**(karolinska {k['n_k']:,}, radboud {k['n_r']:,}), 열 4개(image_id, data_provider, isup_grade, gleason_score)뿐이다. "
        f"결측 {k['missing']}개, image_id 중복 {k['dup_id']}개.",
        f"- **라벨 분포가 센터마다 크게 다르다.** ISUP 0·1 비율 karolinska {k['k_low']:.1f}% 대 radboud {k['r_low']:.1f}%, "
        f"ISUP 4·5 비율 {k['k_high']:.1f}% 대 {k['r_high']:.1f}%. 센터 정보만으로도 등급을 어느 정도 짐작할 수 있다는 뜻이다(추정).",
        f"- gleason_score 표기도 센터마다 다르다. ISUP 0을 karolinska는 `0+0`, radboud는 `negative`로 적는다. {bad_txt}",
        f"- 이미지에서 뽑은 파생 피처는 **센터 사이 차이가 크다.** 중앙값 기준 TIFF 파일 크기 karolinska "
        f"{k['mb_med']['karolinska']:.1f}MB 대 radboud {k['mb_med']['radboud']:.1f}MB, "
        f"조직 비율(level 2) {gap.loc['fg_frac', 'karolinska']:.3f} 대 {gap.loc['fg_frac', 'radboud']:.3f}.",
        f"- 마스크를 빼면 ISUP과 상관이 가장 큰 파생 피처는 '{NUM[t1][0]}'(전체 Spearman {rho.loc[t1, '전체']:+.2f})다. "
        f"하지만 센터 안에서는 karolinska {rho.loc[t1, 'karolinska']:+.2f}, radboud {rho.loc[t1, 'radboud']:+.2f}로 작아진다. "
        f"전체 상관의 상당 부분은 '센터가 다르면 등급 분포와 슬라이드 모양이 함께 다르다'는 데서 온다(추정). "
        f"마스크 암 비율은 {rho.loc['cancer_frac', '전체']:+.2f}로 크지만, 마스크는 테스트에 없어서 입력으로 쓸 수 없다."
        + (f" 마스크가 없는 슬라이드 {k['no_mask']}장은 모두 radboud다." if k["no_mask"] == k["no_mask_r"] else ""),
    ]
    return "\n".join(lines).replace("-0.", "−0.")
