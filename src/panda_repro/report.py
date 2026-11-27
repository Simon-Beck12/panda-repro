"""Helpers for experiment notebooks: loading results, summary tables and plots.

Notebooks only import from here and display; all logic lives in .py files.
"""

from __future__ import annotations

import datetime as _dt
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

MAX_THUMB_SIDE = 512  # slide images shown in notebooks are downscaled to this
TILE = 256
N_TILES = 36
BLANK_MEAN = 240


# ---------------------------------------------------------------- context
def project_root(start: Path | None = None) -> Path:
    p = (start or Path.cwd()).resolve()
    for d in [p, *p.parents]:
        if (d / "pyproject.toml").exists():
            return d
    raise FileNotFoundError("pyproject.toml not found above " + str(p))


def git_head(root: Path | None = None) -> str:
    root = root or project_root()
    out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root,
                         capture_output=True, text=True, check=True)
    return out.stdout.strip()


def header(purpose: str, instructions: list[str]) -> str:
    lines = [f"목적: {purpose}",
             f"날짜: {_dt.date.today().isoformat()}",
             f"git 커밋: {git_head()}",
             "받은 지시 요약:"]
    lines += [f"  - {s}" for s in instructions]
    return "\n".join(lines)


# ---------------------------------------------------------------- inputs
def load_train(root: Path | None = None) -> pd.DataFrame:
    return pd.read_csv((root or project_root()) / "data" / "train.csv")


def provider_grade_table(train: pd.DataFrame) -> pd.DataFrame:
    t = pd.crosstab(train.data_provider, train.isup_grade, margins=True, margins_name="합계")
    t.columns.name = "isup_grade"
    return t


def zip_listing_summary(root: Path | None = None) -> pd.DataFrame:
    """Summarise data/logs/ziplist.txt (output of `unzip -l`)."""
    path = (root or project_root()) / "data" / "logs" / "ziplist.txt"
    rows = []
    for line in path.read_text().splitlines()[3:]:
        parts = line.split(maxsplit=3)
        if len(parts) == 4 and parts[0].isdigit():
            rows.append((int(parts[0]), parts[3]))
    df = pd.DataFrame(rows, columns=["bytes", "name"])
    df["folder"] = df.name.map(lambda n: n.split("/")[0] if "/" in n else "(root)")
    s = df.groupby("folder").agg(files=("name", "size"), GB=("bytes", "sum"))
    s.loc["합계"] = [s.files.sum(), s.GB.sum()]
    s["GB"] = (s.GB / 1e9).round(1)
    s["files"] = s.files.astype(int)
    return s


def load_gpu_check(root: Path | None = None) -> dict:
    return json.loads(((root or project_root()) / "docs" / "gpu_check.json").read_text())


def gpu_table(info: dict) -> pd.DataFrame:
    rows = [
        ("CUDA 버전", info["cuda"], "12.8", info["cuda"] == "12.8"),
        ("compute capability", tuple(info["capability"]), (12, 0),
         tuple(info["capability"]) == (12, 0)),
        ("arch list에 sm_120", info["sm_120_in_arch_list"], True, info["sm_120_in_arch_list"]),
        ("B0 1536² AMP 순전파·역전파", info["amp_fwd_bwd_batch1_ok"], True,
         info["amp_fwd_bwd_batch1_ok"]),
        ("최대 배치", info["max_batch"], "-", True),
    ]
    return pd.DataFrame(rows, columns=["항목", "값", "기대", "통과"])


def plan_vs_original() -> pd.DataFrame:
    """Plan section 4-3 vs the 1st place solution (from docs/original_summary.md)."""
    rows = [
        ("해상도", "level 1", "level 1", "level 1", "같음"),
        ("타일 크기 × 개수", "256 × 36", "256 × 36", "192 × 64", "Model 1과 같음"),
        ("모자이크", "6×6 (1536)", "6×6 (1536)", "8×8 (1536)", "Model 1과 같음"),
        ("이동 2세트", "128px", "128px (추론 때만)", "96px (학습 때 50%)", "Model 1 추론과 같음"),
        ("타일 선택", "미정", "픽셀 합 오름차순", "픽셀 합 오름차순", "원본 규칙 따름"),
        ("저장 형식", "JPEG → PNG로 확정", "npz (무손실)", "PNG (무손실)", "PNG로 맞춤"),
    ]
    return pd.DataFrame(rows, columns=["항목", "계획 4-3", "원본 Model 1", "원본 Model 2",
                                       "판단"]).set_index("항목")


# ---------------------------------------------------------------- tiles
def load_manifest(tiles_dir: Path) -> pd.DataFrame:
    return pd.read_csv(tiles_dir / "manifest.csv", keep_default_na=False)


def mosaic_tissue_counts(png: Path, tile: int = TILE, blank_mean: int = BLANK_MEAN):
    """Count tiles of a saved mosaic that are (not pure white, mean < blank_mean)."""
    img = cv2.imread(str(png))
    n = img.shape[0] // tile
    t = img.reshape(n, tile, n, tile, 3).swapaxes(1, 2).reshape(-1, tile * tile * 3)
    return int((t.min(1) < 255).sum()), int((t.mean(1) < blank_mean).sum())


def ensure_blank240(man: pd.DataFrame, tiles_dir: Path, modes=(0, 2)) -> pd.DataFrame:
    """Add n_info240_mode{m} from saved PNGs when the manifest predates that column.

    Values computed this way are capped at N_TILES (only the kept tiles are visible),
    which gives the same short/not-short decision as the grid count.
    """
    man = man.copy()
    for m in modes:
        col = f"n_info240_mode{m}"
        if col not in man.columns:
            man[col] = [mosaic_tissue_counts(tiles_dir / f"mode{m}" / f"{i}.png")[1]
                        for i in man.image_id]
    return man


def short_table(man: pd.DataFrame, modes=(0, 2), n_tiles: int = N_TILES) -> pd.DataFrame:
    ok = man[man["error"] == ""] if "error" in man else man
    rows = {}
    for m in modes:
        for col, name in [(f"n_info_mode{m}", "255"), (f"n_info240_mode{m}", "240")]:
            short = ok[ok[col] < n_tiles]
            counts = short.groupby("data_provider").size()
            rows[f"mode{m} / 빈 타일 기준 {name}"] = {
                "karolinska": int(counts.get("karolinska", 0)),
                "radboud": int(counts.get("radboud", 0)),
                "합계": len(short),
            }
    t = pd.DataFrame(rows).T
    totals = ok.groupby("data_provider").size()
    t.loc["(슬라이드 수)"] = [int(totals.get("karolinska", 0)),
                         int(totals.get("radboud", 0)), len(ok)]
    return t


def tiles_dir_summary(tiles_dir: Path, modes=(0, 2)) -> pd.DataFrame:
    rows = []
    for m in modes:
        files = list((tiles_dir / f"mode{m}").glob("*.png"))
        rows.append((f"mode{m}", len(files), sum(f.stat().st_size for f in files)))
    df = pd.DataFrame(rows, columns=["세트", "PNG 수", "bytes"])
    df.loc[len(df)] = ["합계", df["PNG 수"].sum(), df["bytes"].sum()]
    df["GB"] = (df.pop("bytes") / 1e9).round(2)
    return df.set_index("세트")


def short_rate_by_grade(man: pd.DataFrame, col: str = "n_info240_mode0",
                        n_tiles: int = N_TILES) -> pd.DataFrame:
    t = pd.crosstab(man.isup_grade, man.data_provider,
                    values=(man[col] < n_tiles), aggfunc="mean")
    return (t * 100).round(1).rename_axis(columns=f"못 채움 비율(%) {col}")


def short_list(man: pd.DataFrame, col: str, n_tiles: int = N_TILES) -> pd.DataFrame:
    cols = ["image_id", "data_provider", "isup_grade", "level_h", "level_w", col]
    return man[man[col] < n_tiles][cols].sort_values(col).reset_index(drop=True)


def timing_table(man: pd.DataFrame, wall_s: float | None = None,
                 workers: int | None = None, n_total: int = 10616) -> pd.DataFrame:
    s = man["seconds"]
    wall_s = wall_s if wall_s is not None else float(man["wall_s_total"].iloc[0])
    workers = workers if workers is not None else int(man["workers"].iloc[0])
    rows = [
        ("슬라이드 수", len(man)),
        ("프로세스 수", workers),
        ("슬라이드당 평균(초, 워커 기준)", round(s.mean(), 2)),
        ("슬라이드당 중앙값(초)", round(s.median(), 2)),
        ("슬라이드당 최대(초)", round(s.max(), 2)),
        ("전체 소요(초)", round(wall_s, 1)),
        ("처리량(장/초)", round(len(man) / wall_s, 2)),
        (f"{n_total}장 추정(분)", round(wall_s / len(man) * n_total / 60, 1)),
    ]
    return pd.DataFrame(rows, columns=["항목", "값"]).set_index("항목")


def thumbnail(png: Path, max_side: int = MAX_THUMB_SIDE) -> np.ndarray:
    """Load a mosaic as RGB, downscaled so the long side is <= max_side."""
    img = cv2.cvtColor(cv2.imread(str(png)), cv2.COLOR_BGR2RGB)
    s = max_side / max(img.shape[:2])
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return img


# ---------------------------------------------------------------- plots
def plot_provider_grade(train: pd.DataFrame, ax):
    t = pd.crosstab(train.isup_grade, train.data_provider)
    t.plot.bar(ax=ax, rot=0, color=["#4C72B0", "#DD8452"])
    ax.set_xlabel("ISUP grade")
    ax.set_ylabel("슬라이드 수")
    ax.set_title("기관별 ISUP 등급 분포 (train.csv)")


def plot_gpu(info: dict, ax_mem, ax_tp):
    probe = {int(k): v for k, v in info["probe_peak_mem_GiB"].items()}
    probe[1] = info["batch1_peak_mem_GiB"]
    ok = sorted(k for k, v in probe.items() if v != "OOM")
    oom = sorted(k for k, v in probe.items() if v == "OOM")
    ax_mem.plot(ok, [probe[k] for k in ok], "o-", label="최대 할당 메모리")
    for k in oom:
        ax_mem.axvline(k, color="r", ls="--", lw=1)
    ax_mem.axhline(info["total_mem_GiB"], color="gray", ls=":", label="GPU 총 메모리")
    ax_mem.set_xlabel("배치 크기")
    ax_mem.set_ylabel("GiB")
    ax_mem.set_title("B0 1536² AMP 학습 step 메모리 (빨간 점선 = OOM)")
    ax_mem.legend()
    tp = {int(k): v for k, v in info["train_img_per_s"].items()}
    ax_tp.bar([str(k) for k in tp], list(tp.values()), color="#55A868")
    ax_tp.set_xlabel("배치 크기")
    ax_tp.set_ylabel("img/s")
    ax_tp.set_title("학습 처리량 (순전파+역전파+optimizer)")


def plot_short_by_provider(man: pd.DataFrame, ax, modes=(0, 2), n_tiles: int = N_TILES):
    t = short_table(man, modes, n_tiles).drop(index="(슬라이드 수)")
    t[["karolinska", "radboud"]].plot.barh(ax=ax, color=["#4C72B0", "#DD8452"])
    ax.set_xlabel(f"조직 타일 {n_tiles}장 미만 슬라이드 수")
    ax.set_title("기관별 '못 채움' 슬라이드 수")
    ax.invert_yaxis()


def plot_tissue_hist(man: pd.DataFrame, ax, mode: int = 0, n_tiles: int = N_TILES, cap=120):
    for prov, color in [("karolinska", "#4C72B0"), ("radboud", "#DD8452")]:
        v = man.loc[man.data_provider == prov, f"n_info240_mode{mode}"].clip(upper=cap)
        ax.hist(v, bins=40, range=(0, cap), alpha=0.6, label=prov, color=color)
    ax.axvline(n_tiles, color="k", ls="--", lw=1, label=f"{n_tiles}장")
    ax.set_xlabel(f"조직 타일 수 (평균 < {BLANK_MEAN}, mode{mode}, {cap} 이상은 {cap})")
    ax.set_ylabel("슬라이드 수")
    ax.set_title("슬라이드별 조직 타일 수 분포")
    ax.legend()


def plot_time_hist(man: pd.DataFrame, ax):
    ax.hist(man["seconds"], bins=40, color="#8172B3")
    ax.axvline(man["seconds"].mean(), color="k", ls="--", lw=1,
               label=f"평균 {man['seconds'].mean():.2f}s")
    ax.set_xlabel("슬라이드당 처리 시간 (초, mode0+mode2)")
    ax.set_ylabel("슬라이드 수")
    ax.set_title("처리 시간 분포")
    ax.legend()


def show_thumbnails(man: pd.DataFrame, tiles_dir: Path, fig, n: int = 12, ncols: int = 4,
                    mode: int = 0, seed: int = 0, ids=None):
    pick = man[man.image_id.isin(ids)] if ids is not None else \
        man[man["error"] == ""].sample(n=n, random_state=seed)
    rows = -(-len(pick) // ncols)
    axes = fig.subplots(rows, ncols, squeeze=False).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, (_, r) in zip(axes, pick.iterrows()):
        ax.imshow(thumbnail(tiles_dir / f"mode{mode}" / f"{r.image_id}.png"))
        ax.set_title(f"{r.data_provider[:3]} isup{r.isup_grade} {r.image_id[:8]}\n"
                     f"조직 {r[f'n_info240_mode{mode}']}장(240)", fontsize=8)
    return pick


def setup_matplotlib():
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for name in ["NanumGothic", "Noto Sans CJK KR", "Noto Sans KR", "UnDotum", "Baekmuk Gulim"]:
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 80
    return plt
