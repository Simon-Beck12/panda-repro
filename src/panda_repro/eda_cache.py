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
