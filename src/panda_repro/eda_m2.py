"""Helpers for notebook 10 (Model 2 config, B1 cache, 1-epoch timing, OOF timing). Visualization only."""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from panda_repro.report import project_root, shrink
from panda_repro.tiles_m2 import GRID, TILE, open_cache

ROOT = project_root()
CACHE = ROOT / "data" / "cache"
OUT = ROOT / "outputs" / "model2"
RUN = OUT / "final1_fold0_seed1222_ep1"


def config_table() -> pd.DataFrame:
    lines = (ROOT / "docs" / "model2_train_config.md").read_text().splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("| 항목"))
    rows = []
    for l in lines[start:]:
        if not l.startswith("|"):
            break
        rows.append(l)
    split = lambda r: [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", r.strip().strip("|"))]
    head = split(rows[0])
    body = [[re.sub(r"\*\*|`", "", c) for c in split(r)] for r in rows[2:]]
    return pd.DataFrame(body, columns=head)


def diff_counts(t) -> pd.Series:
    return t["차이"].str.extract(r"^(같음|동등|승인됨|필수 차이 아님, 새 캐시 필요|필수 차이)")[0].value_counts().rename_axis(None)


def cache_tables():
    meta = json.loads((CACHE / "meta_m2.json").read_text())
    ver = json.loads((CACHE / "verify_m2_200.json").read_text())
    gb = meta["bytes_per_mode"] / 1e9
    t1 = pd.DataFrame([
        ("파일", ", ".join(meta["files"].values())),
        ("형태 / dtype / 채널", f"{tuple(meta['shape'])} / {meta['dtype']} / {meta['channels']}"),
        ("규칙", meta["rule"]),
        ("행 순서", meta["row_order"]),
        ("크기", f"mode 하나 {gb:.1f} GB, 두 mode {2 * gb:.1f} GB"),
        ("만든 시간", f"{meta['wall_s'] / 60:.1f}분 ({meta['workers']} 프로세스, mode 0·2 동시)"),
        ("64칸 못 채움 (255 / 240 기준), mode 0", f"{meta['short_255']['0']} / {meta['short_240']['0']}장"),
    ], columns=["항목", "값"])
    t2 = pd.DataFrame([("index.csv 행 수 = 캐시 행 수", ver["rows_match_index"]),
                       ("비교한 장수 (무작위, seed 0)", ver["compared"]),
                       ("mode 0 다른 값 수 / 최대 절대차", f"{ver['total_diff_mode0']} / {ver['max_abs_mode0']}"),
                       ("mode 2 다른 값 수 / 최대 절대차", f"{ver['total_diff_mode2']} / {ver['max_abs_mode2']}")],
                      columns=["확인", "결과"])
    return t1, t2


def tile_sums(m: np.ndarray) -> np.ndarray:
    """(8, 8) grid of tile pixel sums (in millions) as laid out in the mosaic."""
    g = m.reshape(GRID, TILE, GRID, TILE, 3).sum(axis=(1, 3, 4), dtype=np.int64)
    return g / 1e6


def show_colmajor(plt, ids, mode: int = 0):
    """Per slide: mosaic with rank numbers (1..64, column-major) and the 8x8 heat map of tile pixel sums.
    Column-major is correct if sums increase down each column, then continue at the top of the next column."""
    mm = open_cache(CACHE, mode)
    idx = pd.read_csv(CACHE / "index.csv").set_index("image_id")
    fig, ax = plt.subplots(len(ids), 2, figsize=(11, 5.2 * len(ids)), squeeze=False)
    for i, iid in enumerate(ids):
        m = np.asarray(mm[int(idx.loc[iid, "row"])])
        small, s = shrink(m, 512)
        ax[i, 0].imshow(small)
        t = TILE * s
        for k in range(GRID * GRID):
            r, c = k % GRID, k // GRID
            ax[i, 0].text(c * t + 3, r * t + 3, str(k + 1), color="red", fontsize=6, va="top", fontweight="bold")
        ax[i, 0].set_title(f"{iid[:8]} mode {mode}: 숫자 = 선택 순위 (열 우선)", fontsize=9); ax[i, 0].axis("off")
        g = tile_sums(m)
        im = ax[i, 1].imshow(g, cmap="viridis")
        for r in range(GRID):
            for c in range(GRID):
                ax[i, 1].text(c, r, f"{c * GRID + r + 1}", ha="center", va="center", fontsize=6, color="w")
        ok = bool(np.all(np.diff(g.T.ravel()) >= 0))
        ax[i, 1].set_title(f"칸별 픽셀 합(백만), 열 순서로 단조 증가: {ok}", fontsize=9)
        ax[i, 1].set_xticks([]); ax[i, 1].set_yticks([])
        plt.colorbar(im, ax=ax[i, 1], fraction=0.046)
    plt.tight_layout(); plt.show()


def colmajor_check(ids, mode: int = 0) -> pd.DataFrame:
    mm = open_cache(CACHE, mode)
    idx = pd.read_csv(CACHE / "index.csv").set_index("image_id")
    rows = []
    for iid in ids:
        g = tile_sums(np.asarray(mm[int(idx.loc[iid, "row"])]))
        rows.append({"image_id": iid[:8], "열 우선으로 읽으면 단조 증가": bool(np.all(np.diff(g.T.ravel()) >= 0)),
                     "행 우선으로 읽으면 단조 증가": bool(np.all(np.diff(g.ravel()) >= 0))})
    return pd.DataFrame(rows)


def load_run(run=RUN):
    return (json.loads((run / "config.json").read_text()), pd.read_csv(run / "log.csv"),
            pd.read_csv(run / "gpu.csv"))


def load_oof_timing():
    return pd.read_csv(OUT / "oof_timing.csv"), pd.read_csv(OUT / "oof_timing_preds.csv")


def estimates(log, timing, n_folds: int = 5, n_epochs: int = 30, n_slides: int = 10615) -> pd.DataFrame:
    r = log.iloc[-1]
    ep = float(r.epoch_s)
    fold_h = ep * n_epochs / 3600
    rows = [("1 epoch (학습 + 검증)", f"{ep:.0f}초"),
            (f"fold 하나 {n_epochs} epoch", f"{fold_h:.2f}시간"),
            (f"final_1 {n_folds} fold", f"{fold_h * n_folds:.1f}시간")]
    for t in timing.itertuples():
        rows.append((f"OOF {n_slides:,}장 ({t.precision}, 2 mode × TTA 12)", f"{t.est_10615_min:.0f}분 ({t.s_per_slide:.3f}초/장)"))
    return pd.DataFrame(rows, columns=["항목", "추정"])
