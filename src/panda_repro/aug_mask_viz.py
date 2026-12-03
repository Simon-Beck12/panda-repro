"""Three candidate experiments seen on real data, without training (notebook 23).

  mask auxiliary output : 48 x 48 background / benign / cancer map aligned with the Model 2 mosaic
  tile shuffle          : permute the 64 tiles and give each one of the 8 rotations / flips
  cancer-free erase     : turn k tiles white, chosen only among tiles without cancer pixels

Tile coordinates are not stored in the cache, but scripts/make_tiles.py select_tiles() is deterministic
(np.argsort(kind="stable")), so the same grid indices are recomputed from the level 1 image and the mask is cut
at the same places (padding the mask with 0 where the image is padded with 255). Level 1 only, never level 0.
Every random function takes a numpy.random.Generator; nothing uses the global random state.

Unified mask values: 0 background, 1 benign (radboud 1, 2 / karolinska 1), 2 cancer (radboud 3, 4, 5 / karolinska 2).
Mosaic layout: column-major 8 x 8, tile k at row k % 8, column k // 8 (tiles_m2.mosaic_colmajor).
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tifffile

from panda_repro import review_rad as rr
from panda_repro.tiles_m2 import GRID, N_TILES, SIDE, TILE

SEED = 42
N_PER_CELL = 50
ERASE_K = 16
N_SIM = 1000
DOWN = 48
PROVIDERS = ("radboud", "karolinska")
LUT = {"radboud": (0, 1, 1, 2, 2, 2), "karolinska": (0, 1, 2)}
TO_OVERLAY = np.array([0, 2, 5], np.uint8)      # unified 1 -> green, 2 -> red of review_rad.MASK_COLORS
COL = {"radboud": "#4C72B0", "karolinska": "#DD8452"}


# ---------------------------------------------------------------- tile positions and mask tiles
def tile_indices(img: np.ndarray, tile: int = TILE, n_tiles: int = N_TILES, mode: int = 0):
    """Grid indices (row-major over the padded grid, best first) chosen by select_tiles() and the pad
    ((top, bottom), (left, right)). Fewer than n_tiles indices when the grid is small (select_tiles adds white tiles)."""
    h, w = img.shape[:2]
    extra = (tile * mode) // 2
    pad_h = (tile - h % tile) % tile + extra
    pad_w = (tile - w % tile) % tile + extra
    pad = ((pad_h // 2, pad_h - pad_h // 2), (pad_w // 2, pad_w - pad_w // 2))
    padded = np.pad(img, pad + ((0, 0),) * (img.ndim - 2), constant_values=255)
    gh, gw = padded.shape[0] // tile, padded.shape[1] // tile
    sums = padded.reshape(gh, tile, gw, tile, -1).sum(axis=(1, 3, 4), dtype=np.int64).ravel()
    return np.argsort(sums, kind="stable")[:n_tiles], pad


def _cut(a: np.ndarray, idx: np.ndarray, pad, tile: int, n_tiles: int, fill: int) -> np.ndarray:
    padded = np.pad(a, tuple(pad) + ((0, 0),) * (a.ndim - 2), constant_values=fill)
    gw = padded.shape[1] // tile
    out = np.full((n_tiles, tile, tile) + a.shape[2:], fill, a.dtype)
    for j, k in enumerate(idx):
        r, c = divmod(int(k), gw)
        out[j] = padded[r * tile:(r + 1) * tile, c * tile:(c + 1) * tile]
    return out


def cut_image_tiles(img: np.ndarray, idx, pad, tile: int = TILE, n_tiles: int = N_TILES) -> np.ndarray:
    return _cut(img, idx, pad, tile, n_tiles, 255)


def cut_mask_tiles(mask: np.ndarray, idx, pad, tile: int = TILE, n_tiles: int = N_TILES) -> np.ndarray:
    """(n_tiles, tile, tile) mask tiles at the same grid indices; padding and missing tiles are 0 (background)."""
    return _cut(mask, idx, pad, tile, n_tiles, 0)


def unify_mask(mask: np.ndarray, provider: str) -> np.ndarray:
    lut = np.zeros(256, np.uint8)
    lut[:len(LUT[provider])] = LUT[provider]
    return lut[mask]


def tile_class_fracs(mask_tiles: np.ndarray) -> np.ndarray:
    """(n, 3): background / benign / cancer pixel fraction of each unified mask tile."""
    n = len(mask_tiles)
    flat = mask_tiles.reshape(n, -1)
    return np.stack([(flat == v).mean(axis=1) for v in range(3)], axis=1)


def to_mosaic(tiles: np.ndarray) -> np.ndarray:
    """(n, t, t[, c]) -> column-major mosaic (same layout as tiles_m2.mosaic_colmajor, any channel count)."""
    g, t = math.isqrt(len(tiles)), tiles.shape[1]
    x = tiles.reshape((g, g, t, t) + tiles.shape[3:])
    return x.transpose((1, 2, 0, 3) + tuple(range(4, x.ndim))).reshape((g * t, g * t) + tiles.shape[3:])


def from_mosaic(m: np.ndarray, g: int = GRID) -> np.ndarray:
    """Inverse of to_mosaic: tile k = column k // g, row k % g."""
    t = m.shape[0] // g
    x = m.reshape((g, t, g, t) + m.shape[2:])
    return np.ascontiguousarray(x.transpose((2, 0, 1, 3) + tuple(range(4, x.ndim))).reshape((g * g, t, t) + m.shape[2:]))


def downsample_mask(mask_mosaic: np.ndarray, size: int = DOWN) -> np.ndarray:
    """(S, S) -> (size, size); each cell takes the most frequent value of its block (ties -> the smaller value)."""
    b = mask_mosaic.shape[0] // size
    blocks = mask_mosaic.reshape(size, b, size, b).swapaxes(1, 2).reshape(size, size, -1)
    nv = max(3, int(mask_mosaic.max()) + 1)
    return np.stack([(blocks == v).sum(-1) for v in range(nv)], -1).argmax(-1).astype(np.uint8)


# ---------------------------------------------------------------- augmentations
def _dihedral(t: np.ndarray, op: int) -> np.ndarray:
    x = np.rot90(t, op % 4, axes=(0, 1))
    return x[:, ::-1] if op >= 4 else x


def shuffle_tiles(img: np.ndarray, mask: np.ndarray | None, rng: np.random.Generator):
    """Permute the 64 tiles and apply one of 8 rotations / flips to each; the mask gets the same transforms.
    Returns (img, mask or None, perm, ops): new tile j = dihedral(old tile perm[j], ops[j])."""
    ti = from_mosaic(img)
    tm = None if mask is None else from_mosaic(mask)
    n = len(ti)
    perm, ops = rng.permutation(n), rng.integers(0, 8, n)
    oi = np.stack([_dihedral(ti[p], o) for p, o in zip(perm, ops)])
    om = None if tm is None else np.stack([_dihedral(tm[p], o) for p, o in zip(perm, ops)])
    return to_mosaic(oi), (None if om is None else to_mosaic(om)), perm, ops


def cancer_tiles(mask: np.ndarray) -> np.ndarray:
    """(64,) bool: unified mask tile has at least one cancer pixel."""
    return (from_mosaic(mask) == 2).any(axis=(1, 2))


def erase_tiles(img: np.ndarray, mask: np.ndarray | None, k: int, rng: np.random.Generator, cancer_free_only: bool = False):
    """Turn k tiles white (255) and their mask background (0). With cancer_free_only, only tiles without cancer
    pixels are candidates (all of them if fewer than k). Returns (img, mask, erased tile numbers, sorted)."""
    ti = from_mosaic(img)
    tm = None if mask is None else from_mosaic(mask)
    if cancer_free_only:
        if tm is None:
            raise ValueError("cancer_free_only needs a mask")
        cand = np.flatnonzero(~(tm == 2).any(axis=(1, 2)))
    else:
        cand = np.arange(len(ti))
    chosen = np.sort(rng.choice(cand, min(k, len(cand)), replace=False))
    ti[chosen] = 255
    if tm is not None:
        tm[chosen] = 0
    return to_mosaic(ti), (None if tm is None else to_mosaic(tm)), chosen


def p_all_cancer_erased(cancer: np.ndarray, k: int, n_sim: int, rng: np.random.Generator) -> float:
    """Share of n_sim random k-of-64 erasures that remove every cancer tile (nan without cancer tiles)."""
    c = np.flatnonzero(cancer)
    if len(c) == 0:
        return float("nan")
    hit = 0
    for _ in range(n_sim):
        hit += bool(np.isin(c, rng.choice(len(cancer), k, replace=False)).all())
    return hit / n_sim


def p_all_cancer_erased_exact(n_cancer: int, k: int = ERASE_K, n: int = N_TILES) -> float:
    if n_cancer == 0:
        return float("nan")
    return 0.0 if n_cancer > k else math.comb(n - n_cancer, k - n_cancer) / math.comb(n, k)


def slide_rng(image_id: str, salt: int) -> np.random.Generator:
    return np.random.default_rng([SEED, salt, int(image_id[:8], 16)])


# ---------------------------------------------------------------- one slide
def read_level1(path: Path) -> np.ndarray:
    with tifffile.TiffFile(path) as t:
        if len(t.pages) < 2:
            raise ValueError(f"{path.name}: fewer than 2 levels")
        return t.pages[1].asarray()


def slide_mosaics(root: Path, image_id: str, provider: str, mode: int = 0) -> dict:
    """Rebuilt image mosaic, unified mask mosaic (None without a usable mask), mask tiles and status."""
    img = read_level1(root / "data/train_images" / f"{image_id}.tiff")
    idx, pad = tile_indices(img, TILE, N_TILES, mode)
    out = {"img": to_mosaic(cut_image_tiles(img, idx, pad)), "mask": None, "mask_tiles": None,
           "img_l1_shape": "x".join(map(str, img.shape[:2])), "mask_l1_shape": None, "shape_match": None,
           "n_selected": len(idx), "status": "missing"}
    p = rr.mask_path(root, image_id)
    if p.exists():
        m = read_level1(p)[..., 0]
        out["mask_l1_shape"] = "x".join(map(str, m.shape))
        out["shape_match"] = m.shape == img.shape[:2]
        if not out["shape_match"]:
            out["status"] = "shape_mismatch"
        elif not (unify_mask(m, provider) > 0).any():
            out["status"] = "empty"
        else:
            mt = cut_mask_tiles(unify_mask(m, provider), idx, pad)
            out.update(mask=to_mosaic(mt), mask_tiles=mt, status="ok")
    return out


def slide_stats(root: Path, image_id: str, provider: str, isup: int, cache_mosaic: np.ndarray, mode: int = 0):
    """(slide row, tile rows) for the stats script."""
    t0 = time.perf_counter()
    s = slide_mosaics(root, image_id, provider, mode)
    diff = int(np.abs(s["img"].astype(np.int16) - np.asarray(cache_mosaic, np.int16)).max())
    row = {"image_id": image_id, "provider": provider, "isup": isup, "mask_status": s["status"], "has_mask": s["status"] == "ok",
           "img_l1_shape": s["img_l1_shape"], "mask_l1_shape": s["mask_l1_shape"], "shape_match": s["shape_match"],
           "n_selected": s["n_selected"], "max_pixel_diff": diff, "n_cancer_tiles": np.nan, "n_tissue_tiles": np.nan,
           "n_cancer_free_tissue_tiles": np.nan, "p_all_cancer_erased_sim": np.nan, "p_all_cancer_erased_exact": np.nan}
    tiles = pd.DataFrame({"image_id": image_id, "provider": provider, "isup": isup, "tile": np.arange(N_TILES),
                          "row": np.arange(N_TILES) % GRID, "col": np.arange(N_TILES) // GRID})
    if s["status"] == "ok":
        f = tile_class_fracs(s["mask_tiles"])
        tiles["bg_frac"], tiles["benign_frac"], tiles["cancer_frac"] = f[:, 0], f[:, 1], f[:, 2]
        cancer, tissue = f[:, 2] > 0, f[:, 1] + f[:, 2] > 0
        row.update(n_cancer_tiles=int(cancer.sum()), n_tissue_tiles=int(tissue.sum()),
                   n_cancer_free_tissue_tiles=int((tissue & ~cancer).sum()),
                   p_all_cancer_erased_sim=p_all_cancer_erased(cancer, ERASE_K, N_SIM, slide_rng(image_id, 1)),
                   p_all_cancer_erased_exact=p_all_cancer_erased_exact(int(cancer.sum())))
    else:
        tiles["bg_frac"] = tiles["benign_frac"] = tiles["cancer_frac"] = np.nan
    row["seconds"] = round(time.perf_counter() - t0, 3)
    return row, tiles


def draw_sample(index: pd.DataFrame, seed: int = SEED, n: int = N_PER_CELL) -> pd.DataFrame:
    """n slides per (center, ISUP) among non-excluded cache rows, then shuffled (so the first 20 mix the cells)."""
    rng = np.random.default_rng(seed)
    ok = index[~index.excluded.astype(bool)]
    parts = []
    for p in PROVIDERS:
        for i in range(6):
            c = ok[(ok.provider == p) & (ok.isup == i)].sort_values("image_id")
            parts.append(c.iloc[np.sort(rng.choice(len(c), n, replace=False))])
    s = pd.concat(parts, ignore_index=True)
    return s.iloc[rng.permutation(len(s))].reset_index(drop=True)


# ---------------------------------------------------------------- notebook: tables
def out_dir(root: Path) -> Path:
    return root / "outputs/aug_mask_viz"


def load(root: Path) -> dict:
    o = out_dir(root)
    return {"slides": pd.read_csv(o / "slide_stats.csv"), "tiles": pd.read_csv(o / "tile_stats.csv"),
            "runs": pd.read_csv(o / "run_times.csv"), "repro": pd.read_csv(o / "repro_check.csv"),
            "repro_values": pd.read_csv(o / "repro_check_values.csv")}


def verify_table(sl: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, d in [(p, sl[sl.provider == p]) for p in PROVIDERS] + [("합계", sl)]:
        rows.append({"센터": name, "슬라이드": len(d), "픽셀 차 최대값 (재구성 대 캐시)": int(d.max_pixel_diff.max()),
                     "픽셀 차가 0이 아닌 슬라이드": int((d.max_pixel_diff != 0).sum()),
                     "마스크·이미지 level 1 크기 불일치": int((d.mask_status == "shape_mismatch").sum()),
                     "마스크 파일 없음": int((d.mask_status == "missing").sum()), "빈 마스크": int((d.mask_status == "empty").sum()),
                     "마스크 사용 가능": int(d.has_mask.sum())})
    return pd.DataFrame(rows).set_index("센터")


def pick_examples(sl: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """1 slide with a usable mask and >= 1 cancer tile (ISUP >= 1) per (center, ISUP)."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in PROVIDERS:
        for i in range(6):
            c = sl[(sl.provider == p) & (sl.isup == i) & sl.has_mask].sort_values("image_id")
            if i > 0:
                c = c[c.n_cancer_tiles > 0]
            rows.append(c.iloc[int(rng.integers(len(c)))])
    return pd.DataFrame(rows)[["image_id", "provider", "isup", "n_cancer_tiles", "n_cancer_free_tissue_tiles"]].reset_index(drop=True)


def time_table(root: Path, sl: pd.DataFrame, n: int = 100, seed: int = SEED) -> pd.DataFrame:
    """CPU ms per mosaic of each augmentation, averaged over the first n slides with a usable mask (loading excluded)."""
    from panda_repro.augment_f2 import geometric_transform
    d = sl[sl.has_mask].head(n)
    data = [slide_mosaics(root, r.image_id, r.provider) for r in d.itertuples()]
    rng = np.random.default_rng(seed)
    geo = geometric_transform()
    geo.set_random_seed(seed)
    fns = {"기존 final_2 기하 증강 (참고, 이미지+마스크)": lambda x: geo(image=x["img"], mask=x["mask"]),
           "타일 섞기 (shuffle_tiles)": lambda x: shuffle_tiles(x["img"], x["mask"], rng),
           "무작위 16장 지우기 (erase_tiles)": lambda x: erase_tiles(x["img"], x["mask"], ERASE_K, rng),
           "암 없는 16장 지우기 (erase_tiles, cancer_free_only)": lambda x: erase_tiles(x["img"], x["mask"], ERASE_K, rng, True),
           "48×48 마스크 (downsample_mask)": lambda x: downsample_mask(x["mask"])}
    rows = []
    for name, f in fns.items():
        t = []
        for x in data:
            t0 = time.process_time()
            f(x)
            t.append(time.process_time() - t0)
        rows.append({"함수": name, "장수": len(data), "CPU ms/장 (평균)": round(1000 * np.mean(t), 2),
                     "CPU ms/장 (최대)": round(1000 * np.max(t), 2)})
    return pd.DataFrame(rows).set_index("함수")


# ---------------------------------------------------------------- notebook: figures
def overlay(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Unified mask over the image: benign green, cancer red (review_rad.overlay colors)."""
    return rr.overlay(img, TO_OVERLAY[mask])


def _small(a: np.ndarray, px: int) -> np.ndarray:
    return cv2.resize(a, (px, px), interpolation=cv2.INTER_AREA if a.ndim == 3 else cv2.INTER_NEAREST)


def _boxes(ax, tiles: np.ndarray, color: str, px: int, lw: float = 1.2):
    from matplotlib.patches import Rectangle
    t = px / GRID
    for k in np.flatnonzero(tiles):
        r, c = k % GRID, k // GRID
        ax.add_patch(Rectangle((c * t + 0.5, r * t + 0.5), t - 1, t - 1, fill=False, ec=color, lw=lw))


def _show(ax, im, title=None):
    ax.imshow(im)
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=8)


def plot_mask_alignment(root: Path, ex: pd.DataFrame, fig, px: int = 384):
    axes = fig.subplots(6, 6)
    for j, p in enumerate(PROVIDERS):
        for i in range(6):
            r = ex[(ex.provider == p) & (ex.isup == i)].iloc[0]
            s = slide_mosaics(root, r.image_id, p)
            d = downsample_mask(s["mask"])
            up = cv2.resize(d, (SIDE, SIDE), interpolation=cv2.INTER_NEAREST)
            a = 3 * j
            _show(axes[i, a], _small(s["img"], px), f"{p} ISUP {i} {r.image_id[:8]}")
            _show(axes[i, a + 1], _small(overlay(s["img"], s["mask"]), px), "통일 마스크 겹침")
            _show(axes[i, a + 2], _small(overlay(s["img"], up), px), "48×48 마스크 겹침")


def plot_columns(tiles: pd.DataFrame, ax):
    t = tiles.dropna(subset=["cancer_frac"]).copy()
    t["tissue_frac"] = t.benign_frac + t.cancer_frac
    for p, ls in zip(PROVIDERS, ("-", "--")):
        g = t[t.provider == p].groupby("col")
        ax.plot(g.tissue_frac.mean(), ls, marker="o", color="#55A868", label=f"{p} 조직 비율")
        ax.plot(g.cancer_frac.mean(), ls, marker="s", color="#C44E52", label=f"{p} 암 비율")
    ax.set_xticks(range(GRID))
    ax.set_xlabel("모자이크 열 (0 = 왼쪽, 타일 0~7)")
    ax.set_ylabel("타일 픽셀 중 평균 비율")
    ax.set_title("열별 평균 조직·암 비율 (mode 0, 마스크 있는 슬라이드)")
    ax.legend(fontsize=8)


def plot_cancer_hist(tiles: pd.DataFrame, sl: pd.DataFrame, axes):
    t = tiles.dropna(subset=["cancer_frac"])
    t = t[t.cancer_frac > 0]
    bins = np.linspace(0, 1, 21)
    for ax, p in zip(axes[:2], PROVIDERS):
        for i in range(1, 6):
            v = t[(t.provider == p) & (t.isup == i)].cancer_frac
            ax.hist(v, bins=bins, histtype="step", lw=1.4, density=True, label=f"ISUP {i} ({len(v):,}타일)")
        ax.set_title(f"{p}: 암 타일의 암 픽셀 비율", fontsize=10)
        ax.set_xlabel("타일 내 암 비율 (암 픽셀 > 0인 타일만)")
        ax.set_ylabel("밀도")
        ax.legend(fontsize=7)
    k = sl[sl.has_mask]
    for j, p in enumerate(PROVIDERS):
        d = k[k.provider == p]
        b = axes[2].boxplot([d[d.isup == i].n_cancer_tiles for i in range(6)], positions=np.arange(6) + (j - 0.5) * 0.38,
                            widths=0.35, patch_artist=True, flierprops={"markersize": 2})
        for patch in b["boxes"]:
            patch.set_facecolor(COL[p])
            patch.set_alpha(0.7)
        axes[2].plot([], [], color=COL[p], lw=8, alpha=0.7, label=p)
    axes[2].set_xticks(range(6), range(6))
    axes[2].set_xlabel("라벨 ISUP")
    axes[2].set_ylabel("슬라이드당 암 타일 수 (64장 중)")
    axes[2].set_title("슬라이드당 암 타일 수", fontsize=10)
    axes[2].legend(fontsize=8)


def plot_erase(sl: pd.DataFrame, axes):
    k = sl[sl.has_mask]
    bins = np.arange(0, 66, 2)
    for p in PROVIDERS:
        axes[0].hist(k[(k.provider == p) & (k.isup > 0)].n_cancer_free_tissue_tiles, bins=bins, alpha=0.55, color=COL[p],
                     label=f"{p} (ISUP ≥ 1)")
    axes[0].axvline(ERASE_K, color="k", ls=":", lw=1)
    axes[0].text(ERASE_K, axes[0].get_ylim()[1] * 0.95, f" {ERASE_K}장", fontsize=8, va="top")
    axes[0].set_xlabel("슬라이드당 암 없는 조직 타일 수")
    axes[0].set_ylabel("슬라이드 수")
    axes[0].set_title("암 없는 조직 타일 수 (ISUP ≥ 1)", fontsize=10)
    axes[0].legend(fontsize=8)
    x = np.arange(1, 6)
    for j, p in enumerate(PROVIDERS):
        d = k[(k.provider == p) & (k.isup > 0)]
        v = d.groupby("isup").p_all_cancer_erased_sim.mean().reindex(x)
        bars = axes[1].bar(x + (j - 0.5) * 0.38, v, 0.38, color=COL[p], label=p)
        for bar, val in zip(bars, v):
            axes[1].text(bar.get_x() + bar.get_width() / 2, val, f"{val:.1%}", ha="center", va="bottom", fontsize=7)
    axes[1].set_xticks(x)
    axes[1].set_xlabel("라벨 ISUP")
    axes[1].set_ylabel("슬라이드 평균 확률")
    axes[1].set_title(f"무작위 {ERASE_K}장 지우기에서 암 타일이 모두 사라질 확률", fontsize=10)
    axes[1].legend(fontsize=8)


def plot_augmentations(root: Path, ex: pd.DataFrame, fig, px: int = 320, seed: int = SEED):
    from panda_repro.augment_f2 import geometric_transform
    geo = geometric_transform()
    geo.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    rows = [ex[(ex.provider == p) & (ex.isup == i)].iloc[0] for p in PROVIDERS for i in (1, 4)]
    axes = fig.subplots(len(rows), 5)
    names = ["원본", "기존 final_2 기하 증강", "타일 섞기", f"무작위 {ERASE_K}장 지우기", f"암 없는 {ERASE_K}장 지우기"]
    for a, r in zip(axes, rows):
        s = slide_mosaics(root, r.image_id, r.provider)
        img, mask = s["img"], s["mask"]
        g = geo(image=img, mask=mask)
        sh_i, sh_m, _, _ = shuffle_tiles(img, mask, rng)
        e1_i, e1_m, e1 = erase_tiles(img, mask, ERASE_K, rng)
        e2_i, e2_m, e2 = erase_tiles(img, mask, ERASE_K, rng, cancer_free_only=True)
        panels = [(img, mask, None), (g["image"], g["mask"], None), (sh_i, sh_m, None), (e1_i, e1_m, e1), (e2_i, e2_m, e2)]
        for j, (ax, (im, m, er)) in enumerate(zip(a, panels)):
            sub = f"{r.provider} ISUP {r.isup} {r.image_id[:8]}" if j == 0 else ""
            if er is not None:
                sub = f"지운 암 타일 {cancer_tiles(mask)[er].sum()}장 / 남은 암 타일 {cancer_tiles(m).sum()}장"
            _show(ax, _small(overlay(im, m), px), f"{names[j]}\n{sub}")
            if j != 1:
                _boxes(ax, cancer_tiles(m), "yellow", px)
            if er is not None:
                _boxes(ax, np.isin(np.arange(N_TILES), er), "red", px)
