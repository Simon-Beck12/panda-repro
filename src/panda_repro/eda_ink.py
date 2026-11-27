"""Helpers for notebook 05 (ink tiles among the selected 36). Visualization only."""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from panda_repro.ink import GRID, TILE, TILE_FG_MIN, TILE_INK_MIN, load_mosaic, split_tiles, tile_ink
from panda_repro.report import project_root

ROOT = project_root()
DATA = ROOT / "data"
TILES0 = DATA / "tiles" / "mode0"
BINS = [-1, 0, 3, 8, 17, 36]
BIN_LABELS = ["0", "1-3", "4-8", "9-17", "18-36"]


def load():
    return pd.read_csv(DATA / "pen_tiles.csv", keep_default_na=False)


def input_summary(df) -> pd.DataFrame:
    t = pd.crosstab(df.set, df.data_provider, margins=True)
    t.columns.name = None
    return t


def rule_table() -> pd.DataFrame:
    return pd.DataFrame([
        ("대상", "data/tiles/mode0 모자이크 1536², 256px 타일 36장(선택 순서 = 픽셀 합 오름차순)"),
        ("배경 픽셀", "세 채널 모두 ≥ 220"),
        ("잉크 픽셀", "파랑 B−R≥40 & B−G≥40 / 초록 G−R≥20 / 검정 세 채널 ≤ 50"),
        ("잉크 타일", f"타일 안 비배경 픽셀 중 한 색 비율 ≥ {TILE_INK_MIN}, 비배경 비율 ≥ {TILE_FG_MIN}"),
        ("control", "펜 의심이 아닌 슬라이드 629장 무작위(seed 0), 제외 1장 뺌")], columns=["항목", "규칙"])


def ratio_table(df) -> pd.DataFrame:
    """Distribution of n_ink (of 36) per set."""
    b = pd.cut(df.n_ink, BINS, labels=BIN_LABELS)
    t = pd.crosstab(df.set, b)
    s = df.groupby("set").agg(평균=("n_ink", "mean"), 중앙값=("n_ink", "median"),
                              평균비율pct=("n_ink", lambda x: 100 * x.mean() / 36),
                              앞12장평균=("n_ink_first12", "mean"))
    return pd.concat([t, s.round(2)], axis=1)


def ratio_by(df, col) -> pd.DataFrame:
    p = df[df.set == "pen_suspect"]
    return p.groupby(col).agg(장수=("n_ink", "size"), 잉크타일평균=("n_ink", "mean"),
                              비율pct=("n_ink", lambda x: 100 * x.mean() / 36),
                              앞12장평균=("n_ink_first12", "mean")).round(2)


def rank_rate(df) -> pd.DataFrame:
    """P(tile at selection rank r is ink) per set, r = 0..35."""
    rows = {}
    for s, d in df.groupby("set"):
        hits = np.zeros(36)
        for ranks in d.ink_ranks:
            if ranks:
                hits[np.array(ranks.split(), dtype=int)] += 1
        rows[s] = hits / len(d)
    return pd.DataFrame(rows)


def plot_hist(df, ax):
    for s, c in [("control", "#4C72B0"), ("pen_suspect", "#C44E52")]:
        ax.hist(df[df.set == s].n_ink / 36 * 100, bins=np.arange(0, 102, 100 / 36 * 2),
                alpha=0.6, color=c, label=s)
    ax.set_xlabel("36장 중 잉크 타일 비율 (%)"); ax.set_ylabel("슬라이드 수")
    ax.set_title("슬라이드별 잉크 타일 비율"); ax.legend()


def plot_rank(rr, ax):
    for s, c in [("control", "#4C72B0"), ("pen_suspect", "#C44E52")]:
        ax.plot(rr.index, rr[s] * 100, marker="o", ms=3, color=c, label=s)
    ax.set_xlabel("선택 순위 (0 = 픽셀 합이 가장 작은 타일)"); ax.set_ylabel("잉크 타일 확률 (%)")
    ax.set_title("선택 순위별 잉크 타일 확률"); ax.legend()


def outlined_mosaic(image_id, max_side=512):
    m = load_mosaic(TILES0 / f"{image_id}.png")
    ink = tile_ink(m)["ink"]
    s = max_side / m.shape[0]
    small = cv2.resize(m, (max_side, max_side), interpolation=cv2.INTER_AREA)
    t = TILE * s
    for k in np.nonzero(ink)[0]:
        r, c = divmod(k, GRID)
        cv2.rectangle(small, (int(c * t) + 1, int(r * t) + 1), (int((c + 1) * t) - 2, int((r + 1) * t) - 2),
                      (255, 0, 0), 2)
    return small


def show_top(df, plt, n=12, set_name="pen_suspect", title=None):
    d = df[df.set == set_name].sort_values(["n_ink", "n_ink_first12"], ascending=False).head(n)
    rows = int(np.ceil(n / 4))
    fig, ax = plt.subplots(rows, 4, figsize=(14, 3.7 * rows), squeeze=False)
    for a, (_, r) in zip(ax.flat, d.iterrows()):
        a.imshow(outlined_mosaic(r.image_id)); a.axis("off")
        col = r.pen_color or "-"
        a.set_title(f"{r.image_id[:8]} {r.data_provider[:3]} isup{r.isup_grade} {col}\n"
                    f"잉크 {r.n_ink}/36, 앞 12장 중 {r.n_ink_first12}", fontsize=9)
    for a in ax.flat[len(d):]:
        a.axis("off")
    fig.suptitle(title or f"{set_name} 잉크 타일 수 상위 {n}장 (빨간 테두리 = 잉크 타일, 왼쪽 위부터 선택 순서)")
    plt.tight_layout(); plt.show()


def show_border_tiles(df, plt, lo=TILE_INK_MIN, hi=0.15, n=12, seed=0):
    """Tiles just above the ink threshold, to eyeball the rule."""
    rng = np.random.default_rng(seed)
    cand = []
    for _, r in df[df.set == "pen_suspect"].sample(frac=1, random_state=seed).iterrows():
        v = np.array(r.tile_ink_max.split(), dtype=float)
        for k in np.nonzero((v >= lo) & (v < hi))[0]:
            cand.append((r.image_id, k, v[k]))
        if len(cand) >= 200:
            break
    pick = [cand[i] for i in rng.choice(len(cand), min(n, len(cand)), replace=False)]
    fig, ax = plt.subplots(2, 6, figsize=(15, 5.6))
    for a, (i, k, v) in zip(ax.flat, pick):
        a.imshow(split_tiles(load_mosaic(TILES0 / f"{i}.png"))[k]); a.axis("off")
        a.set_title(f"{i[:8]} #{k}\nink {v:.3f}", fontsize=9)
    fig.suptitle(f"기준 바로 위 타일 예시 (잉크 비율 {lo}~{hi})")
    plt.tight_layout(); plt.show()
