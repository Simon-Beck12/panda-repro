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


# ---------------------------------------------------------------- WSI primer (notebook 00)
# Visualization helpers only. The tile-selection rule itself lives in scripts/make_tiles.py;
# `grid_selection` recomputes the cell positions for drawing and `check_selection` proves that
# it matches make_tiles.select_tiles and the saved PNG.
PRIMER_GRADES = (0, 3, 5)


def pick_primer_slides(seed: int = 42, root: Path | None = None) -> pd.DataFrame:
    """One slide per provider x ISUP {0, 3, 5} from folds.csv (excluded / low-tissue slides skipped)."""
    root = root or project_root()
    folds = pd.read_csv(root / "data" / "folds.csv")
    skip = set(pd.read_csv(root / "data" / "exclude.csv").image_id) | \
        set(pd.read_csv(root / "data" / "low_tissue.csv").image_id)
    c = folds[folds.isup.isin(PRIMER_GRADES) & ~folds.image_id.isin(skip)]
    pick = c.groupby(["provider", "isup"], group_keys=False).sample(1, random_state=seed)
    return pick.sort_values(["provider", "isup"]).reset_index(drop=True)


def tiff_path(image_id: str, root: Path | None = None) -> Path:
    return (root or project_root()) / "data" / "train_images" / f"{image_id}.tiff"


def level_table(image_id: str) -> pd.DataFrame:
    """Size, resolution and stored bytes of each pyramid level."""
    import tifffile

    p = tiff_path(image_id)
    rows = []
    with tifffile.TiffFile(p) as t:
        h0 = t.pages[0].shape[0]
        for lv, pg in enumerate(t.pages):
            num, den = pg.tags["XResolution"].value
            unit = pg.tags["ResolutionUnit"].value  # 3 = centimetre
            um = (den / num) * (1e4 if int(unit) == 3 else 25.4e3)
            rows.append({"level": lv, "높이(px)": pg.shape[0], "너비(px)": pg.shape[1],
                         "축소 배율": round(h0 / pg.shape[0]), "µm/픽셀": round(um, 3),
                         "화소 수(백만)": round(pg.shape[0] * pg.shape[1] / 1e6, 1),
                         "압축 저장 크기(MB)": round(sum(pg.databytecounts) / 1e6, 2),
                         "메모리에 펼친 크기(MB)": round(np.prod(pg.shape) / 1e6, 1)})
    df = pd.DataFrame(rows)
    df.attrs["file_mb"] = round(p.stat().st_size / 1e6, 2)
    return df


def read_region(image_id: str, level: int, y: int, x: int, h: int, w: int) -> np.ndarray:
    """Read only the TIFF tiles that cover [y:y+h, x:x+w] of a level (never the whole level)."""
    import tifffile

    with tifffile.TiffFile(tiff_path(image_id)) as t:
        pg, fh = t.pages[level], t.filehandle
        # resolve these before seeking: their first access may read the file and move its position
        decode, jpegtables = pg.decode, pg.jpegtables
        offsets, counts = pg.dataoffsets, pg.databytecounts
        th, tw = pg.tilelength, pg.tilewidth
        H, W = pg.shape[:2]
        across = -(-W // tw)
        out = np.full((h, w, 3), 255, np.uint8)
        for ty in range(max(y, 0) // th, min(y + h, H) // th + 1):
            for tx in range(max(x, 0) // tw, min(x + w, W) // tw + 1):
                i = ty * across + tx
                if tx >= across or i >= len(offsets) or counts[i] == 0:
                    continue
                fh.seek(offsets[i])
                data = fh.read(counts[i])
                seg, _, _ = decode(data, i, jpegtables=jpegtables)
                seg = seg[0]
                y0, x0 = ty * th, tx * tw
                sy0, sx0 = max(y, y0), max(x, x0)
                sy1, sx1 = min(y + h, y0 + th, H), min(x + w, x0 + tw, W)
                if sy1 > sy0 and sx1 > sx0:
                    out[sy0 - y:sy1 - y, sx0 - x:sx1 - x] = seg[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0]
    return out


def read_level_img(image_id: str, level: int) -> np.ndarray:
    import tifffile

    with tifffile.TiffFile(tiff_path(image_id)) as t:
        return t.pages[level].asarray()


def shrink(img: np.ndarray, max_side: int = MAX_THUMB_SIDE):
    """Downscale so the long side is <= max_side; returns (image, scale)."""
    s = min(1.0, max_side / max(img.shape[:2]))
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return img, s


def grid_selection(img: np.ndarray, tile: int = TILE, n_tiles: int = N_TILES, mode: int = 0) -> dict:
    """Cell positions, pixel sums and the chosen cells, in the coordinates of `img` (level 1)."""
    h, w, _ = img.shape
    extra = (tile * mode) // 2
    pad_h = (tile - h % tile) % tile + extra
    pad_w = (tile - w % tile) % tile + extra
    top, left = pad_h // 2, pad_w // 2
    gh, gw = (h + pad_h) // tile, (w + pad_w) // tile
    padded = np.pad(img, ((top, pad_h - top), (left, pad_w - left), (0, 0)), constant_values=255)
    sums = padded.reshape(gh, tile, gw, tile, 3).sum(axis=(1, 3, 4), dtype=np.int64).ravel()
    order = np.argsort(sums, kind="stable")[:n_tiles]
    ys = (order // gw) * tile - top   # cell top-left in image coordinates
    xs = (order % gw) * tile - left
    return {"top": top, "left": left, "gh": gh, "gw": gw, "sums": sums, "order": order,
            "ys": ys, "xs": xs, "tile": tile, "mode": mode, "shape": (h, w)}


def _make_tiles_module(root: Path | None = None):
    import importlib.util

    p = (root or project_root()) / "scripts" / "make_tiles.py"
    spec = importlib.util.spec_from_file_location("make_tiles", p)
    mt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mt)
    return mt


def check_selection(image_id: str, img: np.ndarray, sel: dict) -> pd.DataFrame:
    """Compare the drawn selection with make_tiles.select_tiles and the saved mosaic PNG."""
    mt = _make_tiles_module()
    tiles, n_info, n240 = mt.select_tiles(img, TILE, N_TILES, sel["mode"])
    t = sel["tile"]
    pad = np.pad(img, ((sel["top"], sel["gh"] * t - img.shape[0] - sel["top"]),
                       (sel["left"], sel["gw"] * t - img.shape[1] - sel["left"]), (0, 0)),
                 constant_values=255)
    mine = np.stack([pad[y + sel["top"]:y + sel["top"] + t, x + sel["left"]:x + sel["left"] + t]
                     for y, x in zip(sel["ys"], sel["xs"])])
    png = project_root() / "data" / "tiles" / f"mode{sel['mode']}" / f"{image_id}.png"
    saved = cv2.cvtColor(cv2.imread(str(png)), cv2.COLOR_BGR2RGB)
    return pd.DataFrame([("그림의 36칸 = make_tiles.select_tiles", bool((mine == tiles).all())),
                         ("select_tiles 모자이크 = 저장된 PNG", bool((mt.mosaic(tiles) == saved).all())),
                         ("격자 칸 수", sel["gh"] * sel["gw"]),
                         ("조직 칸 수(255 기준 / 240 기준)", f"{n_info} / {n240}")],
                        columns=["확인", "결과"])


def load_mosaic_png(image_id: str, mode: int = 0) -> np.ndarray:
    png = project_root() / "data" / "tiles" / f"mode{mode}" / f"{image_id}.png"
    return cv2.cvtColor(cv2.imread(str(png)), cv2.COLOR_BGR2RGB)


def plot_pyramid_scale(lv: pd.DataFrame, thumb_l2: np.ndarray, ax):
    """Level rectangles drawn to scale, each filled with the same slide picture."""
    from matplotlib.patches import Rectangle

    H0, W0 = int(lv["높이(px)"].iloc[0]), int(lv["너비(px)"].iloc[0])
    x = 0
    for r in lv.itertuples(index=False):
        level, h, w, um = int(r[0]), int(r[1]), int(r[2]), r[4]
        ax.imshow(thumb_l2, extent=(x, x + w, h, 0))
        ax.add_patch(Rectangle((x, 0), w, h, fill=False, ec="k", lw=1))
        ax.text(x + w / 2, H0 * 1.03, f"level {level}\n{w:,}×{h:,}px\n{um} µm/px",
                ha="center", va="top", fontsize=10)
        x += w + W0 * 0.6
    ax.set_xlim(-W0 * 0.05, x - W0 * 0.3); ax.set_ylim(H0 * 1.22, -H0 * 0.02)
    ax.set_aspect("equal"); ax.axis("off")


def zoom_boxes(image_id: str, cy1: int, cx1: int, l1_half: int = 1024, l0_side: int = 1024):
    """Crops centred on level-1 point (cy1, cx1): level 2 whole, level 1 window, level 0 window.

    Returns list of (image, box_in_this_image_or_None, title).
    """
    l2 = read_level_img(image_id, 2)
    # level 1 window (2*l1_half square) and level 0 window (l0_side square = l0_side/4 at level 1)
    y1, x1 = cy1 - l1_half, cx1 - l1_half
    w1 = read_region(image_id, 1, y1, x1, 2 * l1_half, 2 * l1_half)
    y0, x0 = cy1 * 4 - l0_side // 2, cx1 * 4 - l0_side // 2
    w0 = read_region(image_id, 0, y0, x0, l0_side, l0_side)
    box2 = (x1 / 4, y1 / 4, 2 * l1_half / 4)                       # level-1 window seen at level 2
    box1 = (l1_half - l0_side / 8, l1_half - l0_side / 8, l0_side / 4)  # level-0 window seen at level 1
    return [(l2, box2, f"level 2 전체 ({l2.shape[1]}×{l2.shape[0]}px)"),
            (w1, box1, f"level 1 일부 ({2 * l1_half}×{2 * l1_half}px)"),
            (w0, None, f"level 0 일부 ({l0_side}×{l0_side}px)")]


def plot_zoom(panels, axes):
    from matplotlib.patches import Rectangle

    for ax, (img, box, title) in zip(axes, panels):
        small, s = shrink(img)
        ax.imshow(small); ax.set_title(title, fontsize=10); ax.axis("off")
        if box is not None:
            x, y, side = box
            ax.add_patch(Rectangle((x * s, y * s), side * s, side * s, fill=False, ec="red", lw=2))


def plot_grid_selection(img: np.ndarray, sel: dict, ax, max_side: int = MAX_THUMB_SIDE,
                        numbers: bool = True, color="red", crop_to_selection: bool = False):
    """Level-1 image with the tile grid (grey) and the chosen cells (red, rank 1..36).

    crop_to_selection: show only the bounding box of the chosen cells (+1 cell margin), so the
    cells are drawn larger while the slide picture still stays <= max_side.
    """
    from matplotlib.patches import Rectangle

    t = sel["tile"]
    # view window in padded-grid coordinates (cells), then in image coordinates
    if crop_to_selection:
        r = (sel["ys"] + sel["top"]) // t
        c = (sel["xs"] + sel["left"]) // t
        r0, r1 = max(r.min() - 1, 0), min(r.max() + 2, sel["gh"])
        c0, c1 = max(c.min() - 1, 0), min(c.max() + 2, sel["gw"])
    else:
        r0, r1, c0, c1 = 0, sel["gh"], 0, sel["gw"]
    vy0, vy1 = r0 * t - sel["top"], r1 * t - sel["top"]
    vx0, vx1 = c0 * t - sel["left"], c1 * t - sel["left"]
    canvas = np.full((vy1 - vy0, vx1 - vx0, 3), 255, np.uint8)
    sy0, sy1 = max(vy0, 0), min(vy1, img.shape[0])
    sx0, sx1 = max(vx0, 0), min(vx1, img.shape[1])
    canvas[sy0 - vy0:sy1 - vy0, sx0 - vx0:sx1 - vx0] = img[sy0:sy1, sx0:sx1]
    small, s = shrink(canvas, max_side)
    ax.imshow(small)
    for k in range(r1 - r0 + 1):
        ax.axhline(k * t * s, color="0.6", lw=0.4)
    for k in range(c1 - c0 + 1):
        ax.axvline(k * t * s, color="0.6", lw=0.4)
    for rank, (y, x) in enumerate(zip(sel["ys"], sel["xs"]), 1):
        px, py = (x - vx0) * s, (y - vy0) * s
        ax.add_patch(Rectangle((px, py), t * s, t * s, fill=False, ec=color, lw=1.2))
        if numbers:
            ax.text(px + t * s / 2, py + t * s / 2, str(rank), color=color, fontsize=7,
                    ha="center", va="center", fontweight="bold")
    ax.set_xlim(0, small.shape[1]); ax.set_ylim(small.shape[0], 0)
    ax.axis("off")


def plot_mosaic_ranks(m: np.ndarray, ax, max_side: int = MAX_THUMB_SIDE):
    small, s = shrink(m, max_side)
    ax.imshow(small)
    t = TILE * s
    for k in range(N_TILES):
        r, c = divmod(k, 6)
        ax.text(c * t + 6, r * t + 6, str(k + 1), color="red", fontsize=7, ha="left", va="top",
                fontweight="bold")
    for k in range(7):
        ax.axhline(k * t, color="w", lw=0.6); ax.axvline(k * t, color="w", lw=0.6)
    ax.axis("off")


def plot_sum_hist(sel: dict, ax, tile: int = TILE):
    sums = sel["sums"] / 1e6
    white = tile * tile * 3 * 255 / 1e6
    cut = sums[sel["order"][-1]]
    ax.hist(sums, bins=60, color="#4C72B0")
    ax.set_yscale("log")
    ax.axvline(cut, color="red", lw=2, label=f"36번째 칸 = {cut:.2f}M")
    ax.axvline(white, color="0.4", ls="--", lw=1, label=f"완전한 흰색 = {white:.2f}M")
    ax.set_xlabel("칸의 픽셀 합 (백만, 256×256×3 값의 합)"); ax.set_ylabel("칸 수 (로그)")
    ax.legend()


def plot_mode_shift(img: np.ndarray, sel0: dict, sel2: dict, ax, crop=None, max_side=MAX_THUMB_SIDE):
    """Mode 0 (blue) and mode 2 (orange) grid lines over a level-1 crop (y, x, side)."""
    y, x, side = crop
    region = img[max(y, 0):y + side, max(x, 0):x + side]
    small, s = shrink(region, max_side)
    ax.imshow(small)
    t = sel0["tile"]
    for sel, c, lab in [(sel0, "#1f77b4", "mode 0"), (sel2, "#ff7f0e", "mode 2")]:
        for k in range(sel["gh"] + 1):
            v = (k * t - sel["top"] - y) * s
            if 0 <= v <= side * s:
                ax.axhline(v, color=c, lw=1.5)
        for k in range(sel["gw"] + 1):
            v = (k * t - sel["left"] - x) * s
            if 0 <= v <= side * s:
                ax.axvline(v, color=c, lw=1.5, label=lab if k == 0 else None)
    ax.plot([], [], color="#1f77b4", label="mode 0 격자"); ax.plot([], [], color="#ff7f0e", label="mode 2 격자")
    handles, labels = ax.get_legend_handles_labels()
    keep = [(h, l) for h, l in zip(handles, labels) if "격자" in l]
    ax.legend(*zip(*keep), loc="upper right", fontsize=8)
    ax.set_xlim(0, small.shape[1]); ax.set_ylim(small.shape[0], 0); ax.axis("off")


def best_tissue_tile(image_id: str, mode: int = 0) -> tuple[int, np.ndarray]:
    """Selected tile with the most tissue that has no ink (rank index 0-based, tile image)."""
    from panda_repro.ink import split_tiles, tile_ink

    m = load_mosaic_png(image_id, mode)
    t = tile_ink(m)
    ok = np.nonzero(~t["ink"])[0]
    k = int(ok[np.argmax(t["fg_frac"][ok])]) if len(ok) else 0
    return k, split_tiles(m)[k]


def plot_six(pick: pd.DataFrame, plt):
    """Row 1: level-2 slide thumbnails, row 2: their mode-0 mosaics."""
    fig, ax = plt.subplots(2, len(pick), figsize=(3 * len(pick), 7.2))
    for k, (_, r) in enumerate(pick.iterrows()):
        ax[0, k].imshow(shrink(read_level_img(r.image_id, 2), 384)[0])
        ax[0, k].set_title(f"{r.provider} ISUP {r.isup}\n{r.image_id[:8]}", fontsize=9)
        ax[1, k].imshow(shrink(load_mosaic_png(r.image_id), 384)[0])
        ax[1, k].set_title("모자이크 (mode 0)", fontsize=9)
    for a in ax.flat:
        a.axis("off")
    plt.tight_layout(); plt.show()


def plot_glands(pick: pd.DataFrame, plt):
    """One no-ink, most-tissue selected tile per slide (rows: provider, cols: ISUP)."""
    provs = sorted(pick.provider.unique())
    fig, ax = plt.subplots(len(provs), len(PRIMER_GRADES), figsize=(4 * len(PRIMER_GRADES), 4.4 * len(provs)),
                           squeeze=False)
    for i, pv in enumerate(provs):
        for j, g in enumerate(PRIMER_GRADES):
            r = pick[(pick.provider == pv) & (pick.isup == g)].iloc[0]
            k, tile = best_tissue_tile(r.image_id)
            ax[i, j].imshow(tile); ax[i, j].axis("off")
            ax[i, j].set_title(f"{pv} ISUP {g} | {r.image_id[:8]} 칸 {k + 1}", fontsize=9)
    fig.suptitle("참고용, 병리 판독 아님 (level 1, 256×256px ≈ 0.5mm 폭)", color="crimson")
    plt.tight_layout(); plt.show()
