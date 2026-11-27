"""Helpers for notebook 04 (duplicate groups, folds, pen suspects). Visualization only."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from panda_repro.folds import fold_ratio_table, group_stats, make_groups
from panda_repro.report import project_root
from panda_repro.slides import (HASH_BITS, hashes_from_hex, pair_distance_hist, popcounts,
                                similarity_pairs, connected_groups, slide_thumbnail)

ROOT = project_root()
DATA = ROOT / "data"
ORIG_DUP = ROOT.parent / "ref" / "Kaggle-PANDA-1st-place-solution" / "input" / \
    "duplicate_imgids_imghash_thres_090.csv"


def load_inputs():
    feat = pd.read_csv(DATA / "slide_features.csv", keep_default_na=False)
    folds = pd.read_csv(DATA / "folds.csv")
    ex = pd.read_csv(DATA / "exclude.csv")
    low = pd.read_csv(DATA / "low_tissue.csv")
    pen = pd.read_csv(DATA / "pen_suspect.csv")
    return feat, folds, ex, low, pen


def input_summary(feat, folds, ex, low, pen) -> pd.DataFrame:
    rows = [("slide_features.csv", len(feat), f"level 2 phash·잉크 비율, 실패 {int((feat.error != '').sum())}"),
            ("exclude.csv", len(ex), "학습 제외(사유 포함)"),
            ("low_tissue.csv", len(low), "240 기준 조직 타일 10장 미만, 목록만"),
            ("pen_suspect.csv", len(pen), "펜 자국 의심, 목록만"),
            ("folds.csv", len(folds), "image_id, fold, group, provider, isup")]
    return pd.DataFrame(rows, columns=["파일", "행 수", "내용"])


# ---- hash checks --------------------------------------------------------------------
def popcount_table(feat) -> pd.DataFrame:
    pc = popcounts(hashes_from_hex(feat.phash))
    t = pd.Series(pc).value_counts().sort_index()
    ids = {k: ", ".join(feat.image_id[pc == k].str[:8].head(3)) for k in t.index if t[k] < 10}
    return pd.DataFrame({"1인 비트 수": t.index, "슬라이드 수": t.values,
                         "예시(10장 미만일 때)": [ids.get(k, "") for k in t.index]})


def distance_hist(feat) -> np.ndarray:
    return pair_distance_hist(hashes_from_hex(feat.phash))


def distance_summary(hist: np.ndarray) -> pd.DataFrame:
    odd = int(hist[1::2].sum())
    return pd.DataFrame([("전체 쌍", int(hist.sum())), ("홀수 거리 쌍", odd),
                         ("홀수 거리 값", ", ".join(str(d) for d in np.nonzero(hist)[0] if d % 2)),
                         ("거리 ≤ 6 쌍", int(hist[:7].sum())),
                         ("최빈 거리", int(hist.argmax()))], columns=["항목", "값"])


def plot_distance_hist(hist, ax, max_dist=6):
    d = np.arange(HASH_BITS + 1)
    ax.bar(d, np.maximum(hist, 0.5), color=["#C44E52" if x <= max_dist else "#4C72B0" for x in d])
    ax.set_yscale("log"); ax.set_ylim(0.5, None)
    ax.axvline(max_dist + 0.5, color="k", ls="--", lw=1)
    ax.set_xlabel("해밍 거리 (0~64)"); ax.set_ylabel("쌍 수 (로그)")
    ax.set_title(f"전체 쌍 해밍 거리 분포 (빨강: 거리 ≤ {max_dist}, 같은 그룹 후보)")


# ---- threshold comparison -------------------------------------------------------------
def threshold_table(feat, sims=(0.90, 0.93, 0.96)) -> pd.DataFrame:
    hashes = hashes_from_hex(feat.phash)
    orig = set(pd.read_csv(ORIG_DUP).image_id) if ORIG_DUP.exists() else set()
    rows = []
    for s in sims:
        pairs, md = similarity_pairs(hashes, s)
        g = connected_groups(len(feat), pairs)
        st = group_stats(g)
        sizes = np.bincount(g)
        in_multi = sizes[g] > 1
        mixed = feat[in_multi].groupby(g[in_multi]).data_provider.nunique()
        rows.append({"유사도 기준": f"≥ {s:.2f}", "최대 거리": md, "쌍": len(pairs),
                     "2장 이상 그룹": st["groups_multi"], "포함 슬라이드": st["slides_in_multi"],
                     "최대 그룹": st["max_group"], "20장 초과": st["groups_over_20"],
                     "기관 섞인 그룹": int((mixed > 1).sum()),
                     "원본 중복 CSV와 겹침": int(feat.image_id[in_multi].isin(orig).sum())})
    return pd.DataFrame(rows)


def group_sizes(folds) -> pd.Series:
    return folds.group.value_counts()


def plot_group_sizes(folds, ax):
    s = group_sizes(folds)
    s = s[s > 1]
    bins = np.unique(np.round(np.logspace(np.log10(2), np.log10(s.max() + 1), 25)))
    ax.hist(s, bins=bins, color="#4C72B0", edgecolor="w")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("그룹 크기 (장, 로그)"); ax.set_ylabel("그룹 수 (로그)")
    ax.set_title(f"2장 이상 그룹 크기 분포 (그룹 {len(s)}개, 최대 {s.max()}장)")


def big_groups(folds, feat, n=17) -> pd.DataFrame:
    s = group_sizes(folds)
    m = folds.merge(feat[["image_id", "fg_frac"]], on="image_id")
    rows = []
    for g in s.index[:n]:
        x = m[m.group == g]
        rows.append({"group": g, "크기": len(x), "fold": int(x.fold.iloc[0]),
                     "karolinska": int((x.provider == "karolinska").sum()),
                     "radboud": int((x.provider == "radboud").sum()),
                     "등급 수": x.isup.nunique(), "조직 비율 중앙값": round(x.fg_frac.median(), 3)})
    return pd.DataFrame(rows)


# ---- folds --------------------------------------------------------------------------
def fold_count_table(folds, col) -> pd.DataFrame:
    return pd.crosstab(folds.fold, folds[col], margins=True)


def fold_pct_table(folds, col) -> pd.DataFrame:
    t = fold_ratio_table(folds, col).round(2)
    t.loc["max-min(%p)"] = (t.max() - t.min()).round(3)
    return t


def plot_fold_grades(folds, ax):
    t = fold_ratio_table(folds, "isup")
    t.plot.bar(stacked=True, ax=ax, rot=0, colormap="viridis", width=0.7)
    ax.set_xlabel("fold"); ax.set_ylabel("비율 (%)"); ax.set_ylim(0, 100)
    ax.set_title("fold별 ISUP 등급 비율"); ax.legend(title="ISUP", bbox_to_anchor=(1, 1))


# ---- thumbnails ---------------------------------------------------------------------
def thumb(image_id, max_side=256):
    return slide_thumbnail(DATA / "train_images" / f"{image_id}.tiff", max_side)


def example_pairs(feat, folds, dists=(2, 4, 6), seed=0) -> pd.DataFrame:
    """One same-group pair per distance in `dists`."""
    hashes = hashes_from_hex(feat.phash)
    pairs, _ = similarity_pairs(hashes, 0.90)
    p = pd.DataFrame(pairs, columns=["i", "j", "d"])
    rows = []
    for d in dists:
        r = p[p.d == d].sample(1, random_state=seed).iloc[0]
        a, b = feat.iloc[int(r.i)], feat.iloc[int(r.j)]
        rows.append({"d": d, "a": a.image_id, "b": b.image_id,
                     "group": int(folds.set_index("image_id").group[a.image_id]),
                     "a_info": f"{a.data_provider[:3]} isup{a.isup_grade}",
                     "b_info": f"{b.data_provider[:3]} isup{b.isup_grade}"})
    return pd.DataFrame(rows)


def show_pairs(pairs: pd.DataFrame, plt):
    fig, ax = plt.subplots(len(pairs), 2, figsize=(8, 3.6 * len(pairs)))
    for k, r in pairs.reset_index(drop=True).iterrows():
        for c, (i, info) in enumerate([(r.a, r.a_info), (r.b, r.b_info)]):
            ax[k, c].imshow(thumb(i)); ax[k, c].axis("off")
            ax[k, c].set_title(f"거리 {r.d} | group {r.group}\n{i[:8]} {info}", fontsize=9)
    plt.tight_layout(); plt.show()


def show_group_members(folds, feat, group, n=8, seed=0, plt=None):
    x = folds[folds.group == group].sample(n, random_state=seed)
    fig, ax = plt.subplots(2, n // 2, figsize=(3 * n // 2, 7))
    for a, (_, r) in zip(ax.flat, x.iterrows()):
        a.imshow(thumb(r.image_id)); a.axis("off")
        a.set_title(f"{r.image_id[:8]}\n{r.provider[:3]} isup{r.isup}", fontsize=9)
    fig.suptitle(f"group {group} ({(folds.group == group).sum()}장) 중 무작위 {n}장")
    plt.tight_layout(); plt.show()


def show_pen(pen, n=12, seed=0, plt=None):
    x = pd.concat([d.sample(min(len(d), n // 3), random_state=seed)
                   for _, d in pen.groupby("pen_color")])
    if len(x) < n:
        x = pd.concat([x, pen.drop(x.index).sample(n - len(x), random_state=seed)])
    fig, ax = plt.subplots(3, 4, figsize=(14, 11))
    for a, (_, r) in zip(ax.flat, x.head(n).iterrows()):
        a.imshow(thumb(r.image_id)); a.axis("off")
        a.set_title(f"{r.image_id[:8]} {r.data_provider[:3]}\n{r.pen_color} {r.ink_max:.3f}", fontsize=9)
    plt.tight_layout(); plt.show()
