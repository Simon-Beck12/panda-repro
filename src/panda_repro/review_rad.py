"""Radboud slides that final_2 OOF got >= 2 grades wrong: automatic metrics and a blind review sheet.

Read only: final_2 / final_1 / C0 OOF, TIFF level 2 images and masks, the Model 2 mode 0 cache, slide_features.csv,
tissue_m2.csv, low_tissue.csv, the final_2 noise list. No training, inference or model change.

Rules fixed before any metric was computed (notebook 20):
  error group   : radboud, |final_2 pred - isup| >= 2 (415 slides)
  control group : radboud, final_2 pred == isup (error 0)
  sample        : 6 per (direction, ISUP) cell, all slides of a cell with fewer than 6; 4 controls per ISUP; seed 42
  blind order   : errors and controls shuffled together (seed 42), review ids R01..; the answer key is a separate file
  tissue tile   : a 192 px Model 2 tile whose mean is < 240 (same rule as n_info240)
  blur          : median over tissue tiles of the variance of the 3x3 Laplacian of the grey tile; flagged when below
                  the 5th percentile of the control group
  pen           : max ink ratio (blue / green / black) of slide_features.csv >= 0.05 (pen_suspect rule)
  mask ISUP     : radboud mask level 2, channel 0 (3 / 4 / 5 = Gleason pattern). No pattern pixels -> ISUP 0. A pattern
                  counts if it covers >= 5% of the pattern area; primary = largest, secondary = second largest counted
                  pattern (else primary). Slides without a mask get empty label-suspicion columns.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tifffile

SEED = 42
N_PER_CELL, N_CTRL_PER_ISUP = 6, 4
CELLS = [("under", i) for i in (2, 3, 4, 5)] + [("over", i) for i in (0, 1, 2, 3)]
TILE, TISSUE_MEAN = 192, 240
BLUR_PCT = 5
PEN_MIN = 0.05
MASK_MIN_FRAC = 0.05
MASK_COLORS = {1: (190, 190, 190), 2: (0, 150, 0), 3: (255, 210, 0), 4: (255, 120, 0), 5: (210, 0, 0)}
MASK_ALPHA = {1: 0.25, 2: 0.45, 3: 0.55, 4: 0.55, 5: 0.55}


# ---------------------------------------------------------------- groups and samples
def load_groups(root: Path) -> pd.DataFrame:
    """Radboud final_2 OOF rows with err = pred - isup, group 'error' / 'control' / '' and direction."""
    f = pd.read_csv(root / "outputs/model2_final2/final2_oof.csv")
    r = f[f.provider == "radboud"].reset_index(drop=True)
    r["err"] = r.pred - r.isup
    r["group"] = np.where(r.err.abs() >= 2, "error", np.where(r.err == 0, "control", ""))
    r["direction"] = np.where(r.err <= -2, "under", np.where(r.err >= 2, "over", ""))
    return r


def cell_counts(g: pd.DataFrame) -> pd.DataFrame:
    e = g[g.group == "error"]
    rows = [(d, i, int(((e.direction == d) & (e.isup == i)).sum())) for d, i in CELLS]
    t = pd.DataFrame(rows, columns=["direction", "isup", "n"])
    t["n_sample"] = t.n.clip(upper=N_PER_CELL)
    return t


def draw_sample(g: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Error sample (6 per cell, or the whole cell if smaller) + controls (4 per ISUP), in blind order with review ids."""
    rng = np.random.default_rng(seed)
    parts = []
    for d, i in CELLS:
        c = g[(g.group == "error") & (g.direction == d) & (g.isup == i)].sort_values("image_id")
        parts.append(c if len(c) <= N_PER_CELL else c.iloc[np.sort(rng.choice(len(c), N_PER_CELL, replace=False))])
    for i in range(6):
        c = g[(g.group == "control") & (g.isup == i)].sort_values("image_id")
        parts.append(c.iloc[np.sort(rng.choice(len(c), N_CTRL_PER_ISUP, replace=False))])
    s = pd.concat(parts, ignore_index=True)
    s = s.iloc[rng.permutation(len(s))].reset_index(drop=True)
    s.insert(0, "review_id", [f"R{k + 1:02d}" for k in range(len(s))])
    return s


# ---------------------------------------------------------------- metrics
def gleason_to_isup(p: int, s: int) -> int:
    if p + s <= 6:
        return 1
    if (p, s) == (3, 4):
        return 2
    if (p, s) == (4, 3):
        return 3
    return 4 if p + s == 8 else 5


def mask_isup(area: dict) -> tuple[int, str]:
    """area: {3: px, 4: px, 5: px} -> (ISUP, 'p+s' or 'none')."""
    total = sum(area.get(k, 0) for k in (3, 4, 5))
    if total == 0:
        return 0, "none"
    counted = sorted((k for k in (3, 4, 5) if area.get(k, 0) >= MASK_MIN_FRAC * total), key=lambda k: (-area[k], -k))
    p = counted[0]
    s = counted[1] if len(counted) > 1 else p
    return gleason_to_isup(p, s), f"{p}+{s}"


def mask_path(root: Path, image_id: str) -> Path:
    return root / "data/train_label_masks" / f"{image_id}_mask.tiff"


def read_level2(path: Path) -> np.ndarray:
    with tifffile.TiffFile(path) as t:
        return t.pages[min(2, len(t.pages) - 1)].asarray()


def mask_metrics(root: Path, image_id: str) -> dict:
    p = mask_path(root, image_id)
    if not p.exists():
        return {"mask": False}
    m = read_level2(p)[..., 0]
    cnt = np.bincount(m.ravel(), minlength=6)
    isup, gl = mask_isup({k: int(cnt[k]) for k in (3, 4, 5)})
    tissue = int(cnt[1:6].sum())
    return {"mask": True, "mask_isup": isup, "mask_gleason": gl, "mask_tissue_px": tissue,
            "mask_cancer_frac": float(cnt[3:6].sum() / tissue) if tissue else 0.0}


def blur_score(mosaic: np.ndarray) -> tuple[float, int]:
    """(median Laplacian variance over tissue tiles, number of tissue tiles) of a 1536 x 1536 RGB mosaic."""
    grey = cv2.cvtColor(np.ascontiguousarray(mosaic), cv2.COLOR_RGB2GRAY)
    v = []
    for y in range(0, grey.shape[0], TILE):
        for x in range(0, grey.shape[1], TILE):
            t = grey[y:y + TILE, x:x + TILE]
            if t.mean() < TISSUE_MEAN:
                v.append(cv2.Laplacian(t, cv2.CV_64F, ksize=3).var())
    return (float(np.median(v)) if v else float("nan")), len(v)


def label_columns(m: pd.DataFrame) -> pd.DataFrame:
    """Label-suspicion columns; empty where there is no mask."""
    has = m["mask"].astype(bool)
    m["d_mask_label"] = np.where(has, (m.mask_isup - m.isup).abs(), np.nan)
    m["d_mask_pred"] = np.where(has, (m.mask_isup - m.pred).abs(), np.nan)
    closer = (m.d_mask_pred < m.d_mask_label).astype(object)
    m["mask_closer_to_pred"] = closer.where(has, None)
    return m


# ---------------------------------------------------------------- blind review rows
def tissue_crop(img: np.ndarray, mask: np.ndarray | None, margin: float = 0.05):
    nonwhite = img.min(axis=2) < 220
    ys, xs = np.nonzero(nonwhite)
    if len(ys) == 0:
        return img, mask
    h, w = img.shape[:2]
    my, mx = int(margin * h), int(margin * w)
    y0, y1, x0, x1 = max(ys.min() - my, 0), min(ys.max() + my, h), max(xs.min() - mx, 0), min(xs.max() + mx, w)
    return img[y0:y1, x0:x1], (None if mask is None else mask[y0:y1, x0:x1])


def _square(img: np.ndarray, px: int) -> np.ndarray:
    s = px / max(img.shape[:2])
    r = cv2.resize(img, (max(1, round(img.shape[1] * s)), max(1, round(img.shape[0] * s))), interpolation=cv2.INTER_AREA)
    out = np.full((px, px, 3), 255, np.uint8)
    y, x = (px - r.shape[0]) // 2, (px - r.shape[1]) // 2
    out[y:y + r.shape[0], x:x + r.shape[1]] = r
    return out


def overlay(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = img.astype(np.float32)
    for k, c in MASK_COLORS.items():
        sel = mask == k
        out[sel] = (1 - MASK_ALPHA[k]) * out[sel] + MASK_ALPHA[k] * np.array(c, np.float32)
    return out.astype(np.uint8)


def review_row(root: Path, image_id: str, mosaic: np.ndarray, title: str, px: int = 512, with_mask: bool = True) -> np.ndarray:
    """[title bar] + thumbnail | mask overlay | Model 2 mosaic, each px x px. No label, prediction or noise flag.
    with_mask=False (stage 1 of the review): thumbnail | mosaic only; the mask is not read."""
    img = read_level2(root / "data/train_images" / f"{image_id}.tiff")
    mp = mask_path(root, image_id)
    mask = None
    if with_mask and mp.exists():
        mask = read_level2(mp)[..., 0]
        if mask.shape != img.shape[:2]:
            mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    img, mask = tissue_crop(img, mask)
    a = _square(img, px)
    if not with_mask:
        b = None
    elif mask is None:
        b = np.full((px, px, 3), 235, np.uint8)
        cv2.putText(b, "no mask", (px // 2 - 70, px // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (60, 60, 60), 2)
    else:
        b = _square(overlay(img, mask), px)
    c = _square(np.asarray(mosaic), px)
    gap = np.full((px, 4, 3), 255, np.uint8)
    body = np.hstack([a, gap, b, gap, c]) if with_mask else np.hstack([a, gap, c])
    bar = np.full((36, body.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, title, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    return np.vstack([bar, body])


# ---------------------------------------------------------------- group differences (added 2026-12-02)
N_BOOT = 2000


def boot_diff(err: np.ndarray, ctrl: np.ndarray, stat, n: int = N_BOOT, seed: int = SEED) -> dict:
    """stat(error) - stat(control) with a 95% percentile interval; each group resampled with replacement on its own."""
    err, ctrl = np.asarray(err, float), np.asarray(ctrl, float)
    err, ctrl = err[~np.isnan(err)], ctrl[~np.isnan(ctrl)]
    rng = np.random.default_rng(seed)
    d = np.array([stat(rng.choice(err, len(err))) - stat(rng.choice(ctrl, len(ctrl))) for _ in range(n)])
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"n_error": len(err), "n_control": len(ctrl), "error": stat(err), "control": stat(ctrl),
            "diff": stat(err) - stat(ctrl), "ci_lo": lo, "ci_hi": hi, "n_boot": n}


DIFFS = [("blur", "median", "흐림 점수 중앙값"), ("blur_low", "mean", "흐림 비율 (기준 5,900 고정)"),
         ("fg_frac", "median", "조직 비율 중앙값 (level 2)"), ("low_tissue", "mean", "조직 적음 비율 (low_tissue.csv)")]


def diff_table(m: pd.DataFrame, n: int = N_BOOT) -> pd.DataFrame:
    e, c = m[m.group == "error"], m[m.group == "control"]
    rows = []
    for col, st, name in DIFFS:
        f = np.median if st == "median" else np.mean
        rows.append({"metric": col, "stat": st, "name": name, **boot_diff(e[col].astype(float), c[col].astype(float), f, n)})
    return pd.DataFrame(rows)
