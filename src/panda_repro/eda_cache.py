"""Helpers for the memmap-cache part of notebook 05. Visualization only."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from panda_repro.cache import open_cache, read_png_rgb
from panda_repro.report import project_root, shrink

ROOT = project_root()
CACHE = ROOT / "data" / "cache_test"
GPU_IMG_S = 73.3  # docs/gpu_check.json: B0 1536² training throughput (batch 4)


def load():
    meta = json.loads((CACHE / "meta.json").read_text())
    index = pd.read_csv(CACHE / "index.csv")
    verify = pd.read_csv(CACHE / "verify.csv")
    b1 = pd.read_csv(CACHE / "bench.csv").assign(workers=1)
    bp = pd.read_csv(CACHE / "bench_parallel.csv")
    return meta, index, verify, pd.concat([b1, bp], ignore_index=True)


def meta_table(meta, index) -> pd.DataFrame:
    gb = meta["build"]["0"]["bytes"] / 1e9
    rows = [("형태 / dtype / 채널", f"{tuple(meta['shape'])} / {meta['dtype']} / {meta['channels']}"),
            ("파일", "tiles_mode0.npy, tiles_mode2.npy, index.csv, meta.json"),
            ("행 순서", meta["row_order"] + f" (100장 무작위 seed {meta['seed']}, folds 순서 유지)"),
            ("mode 하나 크기 (100장)", f"{gb:.2f} GB ({gb / 100 * 1000:.2f} MB/장)"),
            ("전체 10,616장 예상", f"mode 하나 {gb / 100 * 10616:.1f} GB, 두 mode {2 * gb / 100 * 10616:.1f} GB"),
            ("만드는 시간 (100장, 16 프로세스)", f"mode 0 {meta['build']['0']['seconds']}초, mode 2 {meta['build']['2']['seconds']}초"),
            ("exclude 슬라이드", f"캐시에 포함하고 index.csv `excluded`로 표시 (이 100장 중 {int(index.excluded.sum())}장)")]
    return pd.DataFrame(rows, columns=["항목", "값"])


def verify_table(verify) -> pd.DataFrame:
    return verify.groupby("mode").agg(비교한_장수=("row", "size"), 다른_값_수_합=("n_diff", "sum"),
                                      최대_절대차=("max_abs_diff", "max")).reset_index()


def speed_table(b) -> pd.DataFrame:
    t = b[b["mode"] == 0].groupby(["workers", "state", "source"]).img_per_s.median().unstack("source")
    t["memmap/png 배수"] = (t["memmap"] / t["png"]).round(1)
    return t.reset_index()


def plot_speed(b, ax):
    t = b[b["mode"] == 0].groupby(["workers", "state", "source"]).img_per_s.median().unstack(["state", "source"])
    cols = [("cold", "png"), ("cold", "memmap"), ("warm", "png"), ("warm", "memmap")]
    colors = ["#DD8452", "#4C72B0", "#F5C59F", "#9DB4D8"]
    x = np.arange(len(t.index)); w = 0.2
    for k, (c, col) in enumerate(zip(cols, colors)):
        ax.bar(x + (k - 1.5) * w, t[c], w, color=col, label=f"{c[1]} ({c[0]})")
    ax.axhline(GPU_IMG_S, color="red", ls="--", lw=1.2, label=f"GPU 학습 처리량 {GPU_IMG_S} img/s")
    ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels([f"{w_} 프로세스" for w_ in t.index])
    ax.set_ylabel("img/s (로그, 중앙값 3회)"); ax.set_title("PNG vs memmap 로딩 속도 (mode 0, 100장)")
    ax.legend(fontsize=8, ncol=2)


def show_same(index, plt, k=0):
    """PNG, memmap row and their absolute difference for one slide."""
    r = index.iloc[k]
    png = read_png_rgb(ROOT / "data" / "tiles" / "mode0" / f"{r.image_id}.png")
    mm = np.array(open_cache(CACHE, 0)[r.row])
    d = np.abs(png.astype(np.int16) - mm.astype(np.int16)).max(axis=2)
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.8))
    ax[0].imshow(shrink(png, 512)[0]); ax[0].set_title(f"PNG {r.image_id[:8]}")
    ax[1].imshow(shrink(mm, 512)[0]); ax[1].set_title(f"memmap row {r.row}")
    im = ax[2].imshow(shrink(d.astype(np.uint8), 512)[0], cmap="magma", vmin=0, vmax=1)
    ax[2].set_title(f"|PNG − memmap| 최대 {int(d.max())}")
    for a in ax:
        a.axis("off")
    fig.colorbar(im, ax=ax[2], fraction=0.046)
    plt.tight_layout(); plt.show()


# ---- full mode-0 cache (notebook 06) -------------------------------------------------
FULL = ROOT / "data" / "cache"


def load_full():
    meta = json.loads((FULL / "meta.json").read_text())
    index = pd.read_csv(FULL / "index.csv")
    checks = json.loads((FULL / "verify_200.json").read_text())
    verify = pd.read_csv(FULL / "verify_200.csv")
    return meta, index, checks, verify


def dir_bytes(path, pattern="*.png") -> int:
    return sum(p.stat().st_size for p in path.glob(pattern))


def size_table(meta) -> pd.DataFrame:
    import shutil

    npy = FULL / "tiles_mode0.npy"
    png = dir_bytes(ROOT / "data" / "tiles" / "mode0")
    du = shutil.disk_usage(FULL)
    rows = [("tiles_mode0.npy 파일 크기", f"{npy.stat().st_size / 1e9:.1f} GB ({npy.stat().st_size:,} B)"),
            ("디스크에 실제 할당된 크기", f"{npy.stat().st_blocks * 512 / 1e9:.1f} GB"),
            ("원본 PNG mode 0 합계", f"{png / 1e9:.1f} GB (캐시가 {npy.stat().st_size / png:.2f}배)"),
            ("장당 크기", f"{npy.stat().st_size / meta['shape'][0] / 1e6:.2f} MB (1536×1536×3)"),
            ("만드는 시간 (16 프로세스)", f"{meta['build']['0']['seconds']}초 "
                                       f"({meta['shape'][0] / meta['build']['0']['seconds']:.0f} 장/초)"),
            ("디스크 남은 용량 (지금)", f"{du.free / 1e9:.0f} GB")]
    return pd.DataFrame(rows, columns=["항목", "값"])


def check_table(checks) -> pd.DataFrame:
    rows = [("index.csv 행 수", checks["index_rows"], 10616),
            ("memmap 행 수", checks["memmap_rows"], 10616),
            ("excluded=True 행 수", checks["excluded_rows"], 1),
            ("row 열이 0..N−1", checks["rows_are_0_to_n-1"], True),
            ("image_id 순서 = folds.csv 순서", checks["image_id_order_equals_folds"], True),
            ("PNG와 비교한 장수", checks["compared"], 200),
            ("다른 값 수 합계", checks["total_diff_values"], 0),
            ("최대 절대차", checks["max_abs_diff"], 0)]
    t = pd.DataFrame(rows, columns=["확인", "결과", "기대"])
    t["통과"] = t["결과"] == t["기대"]
    return t


def plot_sizes(ax):
    import shutil

    npy = (FULL / "tiles_mode0.npy").stat().st_size / 1e9
    png = dir_bytes(ROOT / "data" / "tiles" / "mode0") / 1e9
    ram = 125.0
    vals = {"PNG mode 0": png, "memmap mode 0": npy, "RAM": ram,
            "디스크 남은 용량": shutil.disk_usage(FULL).free / 1e9}
    ax.barh(list(vals), list(vals.values()), color=["#DD8452", "#4C72B0", "#8C8C8C", "#55A868"])
    for k, v in enumerate(vals.values()):
        ax.text(v, k, f" {v:.1f} GB", va="center")
    ax.set_xlabel("GB"); ax.set_title("캐시 크기와 메모리·디스크 비교")
    ax.set_xlim(0, max(vals.values()) * 1.2)


def plot_fold_rows(index, ax):
    t = pd.crosstab(index.fold, index.provider)
    t.plot.bar(ax=ax, rot=0, color=["#4C72B0", "#DD8452"])
    ax.set_xlabel("fold"); ax.set_ylabel("행 수"); ax.set_title("캐시 행의 fold × 기관 분포")


def show_rows(index, plt, n=6, seed=1):
    """Random cache rows next to their PNG, plus the excluded (all-white) row."""
    from panda_repro.cache import open_cache

    mm = open_cache(FULL, 0)
    pick = pd.concat([index.sample(n - 1, random_state=seed), index[index.excluded]])
    fig, ax = plt.subplots(2, n, figsize=(3 * n, 6.6))
    for k, (_, r) in enumerate(pick.iterrows()):
        png = read_png_rgb(ROOT / "data" / "tiles" / "mode0" / f"{r.image_id}.png")
        row = np.array(mm[r.row])
        ax[0, k].imshow(shrink(png, 256)[0]); ax[0, k].set_title(f"PNG {r.image_id[:8]}", fontsize=9)
        same = "같음" if (png == row).all() else "다름"
        ax[1, k].imshow(shrink(row, 256)[0])
        ax[1, k].set_title(f"memmap row {r.row} ({same})" + ("\nexcluded" if r.excluded else ""), fontsize=9)
    for a in ax.flat:
        a.axis("off")
    plt.tight_layout(); plt.show()
