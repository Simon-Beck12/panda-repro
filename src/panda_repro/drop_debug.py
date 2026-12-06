"""Why tile dropout (notebook 25) did not raise the OOF QWK: checks without training (notebook 26).

1 label check     : on the notebook 23 600-slide sample, how often one dropout draw erases every cancer tile, a whole
                    Gleason pattern (radboud raw mask values 3 / 4 / 5), or changes the mask-implied ISUP.
2 robustness      : the trained models (folds 0-3) on validation slides with tiles erased at test time.
3 cancer share    : share of cancer tiles among the visible tissue tiles, before and after dropout.
4 error breakdown : where the OOF QWK was lost (ISUP, tissue tile count, cancer share, mask, fold).
5 pipeline check  : real training items (DropF2Dataset -> geometric transform -> brightness / contrast + Cutout).
Every random draw uses a numpy Generator from a fixed SeedSequence. Level 1 masks only.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from panda_repro import aug_mask_viz as av
from panda_repro import dataset_m2drop as dd
from panda_repro import review_rad as rr
from panda_repro.dataset_m2 import M2Dataset, label10
from panda_repro.metrics import qwk
from panda_repro.tiles_m2 import N_TILES, TILE

PATTERNS = (3, 4, 5)
TISSUE_INV = 15                    # inverted RGB mean > 15 (raw mean < 240) = tissue pixel


# ---------------------------------------------------------------- 1 / 3: label check and cancer share
def slide_pattern_pixels(root: Path, image_id: str, mode: int = 0) -> np.ndarray | None:
    """(64, 3) pixel counts of radboud raw mask values 3, 4, 5 in each mosaic tile; None without a usable mask."""
    img = av.read_level1(root / "data/train_images" / f"{image_id}.tiff")
    p = rr.mask_path(root, image_id)
    if not p.exists():
        return None
    m = av.read_level1(p)[..., 0]
    if m.shape != img.shape[:2]:
        return None
    idx, pad = av.tile_indices(img, TILE, N_TILES, mode)
    t = av.cut_mask_tiles(m, idx, pad).reshape(N_TILES, -1)
    return np.stack([(t == v).sum(axis=1) for v in PATTERNS], axis=1)


def isup_from_patterns(counts: np.ndarray) -> int:
    """Mask-implied ISUP from pattern pixel counts (3,) with the biopsy rule (assumed here): primary = most pixels,
    secondary = highest other pattern present (primary if none). 0 if no cancer pixel."""
    present = [p for p, c in zip(PATTERNS, counts) if c > 0]
    if not present:
        return 0
    prim = PATTERNS[int(np.argmax(counts))]
    others = [p for p in present if p != prim]
    sec = max(others) if others else prim
    s = prim + sec
    if s == 6:
        return 1
    if s == 7:
        return 2 if prim == 3 else 3
    return 4 if s == 8 else 5


def label_sim(kind: str, cancer_row, tissue_row, pattern_px, n: int, rng: np.random.Generator) -> dict:
    """n dropout draws on one slide. pattern_px: (64, 3) or None (karolinska / no mask)."""
    cancer = np.asarray(cancer_row) == 1
    tissue = np.asarray(tissue_row) == 1
    has_mask = not (np.asarray(cancer_row) == dd.NO_MASK).all()
    out = {"n_erased": 0.0, "all_cancer_erased": 0.0, "cancer_tiles_erased": 0.0, "pattern_vanished": 0.0,
           "max_pattern_vanished": 0.0, "mask_isup_changed": 0.0, "mask_isup_down": 0.0,
           "cancer_share_before": np.nan, "cancer_share_after": 0.0}
    vis_t = tissue.sum()
    out["cancer_share_before"] = (cancer & tissue).sum() / vis_t if has_mask and vis_t else np.nan
    isup0 = isup_from_patterns(pattern_px.sum(axis=0)) if pattern_px is not None else None
    present0 = pattern_px.sum(axis=0) > 0 if pattern_px is not None else None
    for _ in range(n):
        t = dd.choose_drop(kind, cancer_row, tissue_row, rng)
        keep = np.ones(N_TILES, bool)
        keep[t] = False
        out["n_erased"] += len(t)
        if has_mask:
            out["cancer_tiles_erased"] += int(cancer[t].sum())
            out["all_cancer_erased"] += float(cancer.any() and not (cancer & keep).any())
            vt = (tissue & keep).sum()
            out["cancer_share_after"] += (cancer & tissue & keep).sum() / vt if vt else 0.0
        if pattern_px is not None and present0.any():
            c = pattern_px[keep].sum(axis=0)
            out["pattern_vanished"] += float((present0 & (c == 0)).any())
            out["max_pattern_vanished"] += float(c[np.flatnonzero(present0).max()] == 0)
            i1 = isup_from_patterns(c)
            out["mask_isup_changed"] += float(i1 != isup0)
            out["mask_isup_down"] += float(i1 < isup0)
    for k in out:
        if k != "cancer_share_before":
            out[k] /= n
    if not has_mask:
        for k in ("all_cancer_erased", "cancer_tiles_erased", "cancer_share_after"):
            out[k] = np.nan
    if pattern_px is None or not present0.any():
        for k in ("pattern_vanished", "max_pattern_vanished", "mask_isup_changed", "mask_isup_down"):
            out[k] = np.nan
    out["mask_isup"] = isup0 if isup0 is not None else np.nan
    return out


def label_summary(st: pd.DataFrame) -> pd.DataFrame:
    cols = ["n_erased", "all_cancer_erased", "cancer_tiles_erased", "pattern_vanished", "max_pattern_vanished",
            "mask_isup_changed", "mask_isup_down", "cancer_share_before", "cancer_share_after"]
    g = st.groupby(["kind", "provider", "isup"])[cols].mean()
    g.insert(0, "slides", st.groupby(["kind", "provider", "isup"]).size())
    return g.reset_index()


# ---------------------------------------------------------------- 2: robustness to test-time erasing
CONDITIONS = {"none": (None, 0), "random8": ("random", 8), "random16": ("random", 16),
              "cancer_free16": ("cancer_free", 16), "cancer_only16": ("cancer_only", 16)}


def test_tiles(cond: str, cancer_row, tissue_row, rng: np.random.Generator) -> np.ndarray:
    """Fixed k (not uniform): min(k, candidates). cancer_only = tissue tiles with cancer (none without a mask)."""
    kind, k = CONDITIONS[cond]
    if kind is None:
        return np.array([], int)
    if kind == "cancer_only":
        c = np.asarray(cancer_row)
        cand = np.flatnonzero((np.asarray(tissue_row) == 1) & (c == 1)) if not (c == dd.NO_MASK).all() else np.array([], int)
    else:
        cand = dd.drop_candidates(kind, cancer_row, tissue_row)
    return np.sort(rng.choice(cand, size=min(k, len(cand)), replace=False))


class ErasedValDataset(M2Dataset):
    """Validation items (mode fixed, no augmentation) with test-time erased tiles; the same tiles for every model:
    Generator SeedSequence([seed, cache row, condition number])."""

    def __init__(self, cache_dir: Path, rows: pd.DataFrame, cond: str, seed: int = 7, mode: int = 0):
        super().__init__(cache_dir, rows, fixed_mode=mode)
        self.cond, self.seed_, self.cid = cond, seed, list(CONDITIONS).index(cond)
        self.tc, self.tt = dd.open_tile_cancer(cache_dir, mode), dd.open_tile_tissue(cache_dir, mode)

    def tiles(self, k: int) -> np.ndarray:
        r = int(self.rows.row[k])
        rng = np.random.default_rng(np.random.SeedSequence([self.seed_, r, self.cid]))
        return test_tiles(self.cond, np.asarray(self.tc[r]), np.asarray(self.tt[r]), rng)

    def __getitem__(self, k: int):
        r = int(self.rows.row[k])
        img = dd.erase(255 - np.asarray(self._mmap(self.fixed_mode)[r]), self.tiles(k), 0)
        y = label10(self.rows.isup[k], self.rows.gleason1[k])
        return torch.from_numpy(np.ascontiguousarray(img)), torch.from_numpy(y), torch.tensor(len(self.tiles(k)))


def robust_summary(raw: pd.DataFrame) -> pd.DataFrame:
    """raw: image_id, fold, provider, isup, model, cond, value (sum of sigmoid of the first 5 logits)."""
    from panda_repro.ensemble import to_grade
    rows = []
    base = raw[raw.cond == "none"].set_index(["model", "image_id"]).value
    for (m, c), g in raw.groupby(["model", "cond"], sort=False):
        b = base.loc[m].reindex(g.image_id).values
        for pv in (None, "karolinska", "radboud"):
            s = g if pv is None else g[g.provider == pv]
            bb = b if pv is None else b[(g.provider == pv).values]
            rows.append({"model": m, "cond": c, "provider": pv or "전체", "n": len(s),
                         "qwk": qwk(s.isup, to_grade(s.value), 6), "mean_shift": float((s.value.values - bb).mean()),
                         "mean_abs_shift": float(np.abs(s.value.values - bb).mean()),
                         "grade_changed": float((to_grade(s.value) != to_grade(bb)).mean()),
                         "mean_tiles_erased": float(s.n_erased.mean())})
    t = pd.DataFrame(rows)
    q0 = t[t.cond == "none"].set_index(["model", "provider"]).qwk
    t["qwk_drop"] = t.qwk.values - q0.reindex(pd.MultiIndex.from_frame(t[["model", "provider"]])).values
    return t


# ---------------------------------------------------------------- 4: error breakdown
def slide_features(m: pd.DataFrame, rows: pd.DataFrame, cancer0: np.ndarray, tissue0: np.ndarray) -> pd.DataFrame:
    """Adds n_tissue (mode 0 tissue tiles), has_mask, cancer_share (cancer / tissue tiles, mode 0) and bins."""
    r = m.merge(rows[["image_id", "row"]], on="image_id", validate="one_to_one")
    c, t = cancer0[r.row.values], tissue0[r.row.values]
    has = ~(c == dd.NO_MASK).all(axis=1)
    nt = t.sum(axis=1)
    share = np.where(has, ((c == 1) & (t == 1)).sum(axis=1) / np.maximum(nt, 1), np.nan)
    r = r.assign(n_tissue=nt, has_mask=has, cancer_share=share)
    r["tissue_bin"] = pd.cut(r.n_tissue, [0, 31, 47, 63, 64], labels=["≤31", "32-47", "48-63", "64"])
    r["share_bin"] = pd.cut(r.cancer_share, [-0.01, 0, 0.25, 0.5, 1.0], labels=["0", "≤0.25", "0.25-0.5", ">0.5"])
    return r


def group_table(m: pd.DataFrame, by: str, keys=("F2", "A", "B"), n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Per provider x group: accuracy, mean raw bias, QWK (if >= 2 label classes) and paired bootstrap B-F2, A-F2."""
    rows = []
    for pv in (None, "karolinska", "radboud"):
        d0 = m if pv is None else m[m.provider == pv]
        for gv, d in d0.groupby(by, observed=True):
            row = {"by": by, "group": str(gv), "provider": pv or "전체", "n": len(d)}
            for k in keys:
                row[f"acc_{k}"] = float((d[f"pred_{k}"] == d.isup).mean())
                row[f"bias_{k}"] = float((d[f"raw_{k}"] - d.isup).mean())
            if d.isup.nunique() >= 2 and len(d) >= 30:
                q = {k: qwk(d.isup, d[f"pred_{k}"], 6) for k in keys}
                rng = np.random.default_rng(seed)
                y, p = d.isup.values, {k: d[f"pred_{k}"].values for k in keys}
                bs = {k: np.empty(n_boot) for k in keys}
                for i in range(n_boot):
                    idx = rng.integers(0, len(d), len(d))
                    for k in keys:
                        bs[k][i] = qwk(y[idx], p[k][idx], 6)
                for k in keys:
                    row[f"qwk_{k}"] = q[k]
                for a in ("A", "B"):
                    x = bs[a] - bs["F2"]
                    row[f"{a}-F2"], row[f"{a}-F2_lo"], row[f"{a}-F2_hi"] = q[a] - q["F2"], *np.percentile(x, [2.5, 97.5])
            rows.append(row)
    return pd.DataFrame(rows)


def confusion(m: pd.DataFrame, key: str) -> np.ndarray:
    c = np.zeros((6, 6), int)
    np.add.at(c, (m.isup.values, m[f"pred_{key}"].values), 1)
    return c


# ---------------------------------------------------------------- 5: pipeline check
def visible_tissue(x: torch.Tensor) -> float:
    """Share of tissue pixels (inverted mean > TISSUE_INV / 255) in a float HWC image in [0, 1]."""
    return float((x.mean(dim=-1) > TISSUE_INV / 255).float().mean())


def pipeline_items(ds_list: dict, ks, seed: int):
    """Same seed for every dataset (F2Dataset and DropF2Dataset share mode, geometry and Cutout draws). Yields
    (k, {name: (final float HWC image after brightness / contrast + Cutout, erased tiles or None, mode)})."""
    from panda_repro.augment_f2 import apply_params
    for k in ks:
        out = {}
        for name, ds in ds_list.items():
            np.random.seed(seed + k)
            ds.seed(seed + k)
            x, _, p = ds[k]
            xf = apply_params(x.float().div(255.0)[None], p[None])[0]
            drop = getattr(ds, "last_drop", None)
            out[name] = (xf, None if drop is None else drop[1], None if drop is None else drop[0], p)
        yield k, out


def pre_transform(ds: Dataset, k: int, seed: int):
    """Inverted mosaic after dropout, before the geometric transform (DropF2Dataset only), for the same seed."""
    np.random.seed(seed + k)
    ds.seed(seed + k)
    mode = 2 if (ds.mode_aug and np.random.rand() < 0.5) else ds.fixed_mode
    r = int(ds.rows.row[k])
    img = 255 - np.asarray(ds._mmap(mode)[r])
    tc, tt = ds._tables(mode)
    tiles = dd.choose_drop(ds.kind, np.asarray(tc[r]), np.asarray(tt[r]), ds.drop_rng)
    return dd.erase(img, tiles, 0), tiles, mode


# ---------------------------------------------------------------- notebook 26: loading and figures
COL = {"F2": "#4C72B0", "A": "#DD8452", "B": "#55A868"}
NAMES = {"F2": "final_2", "A": "A 무작위", "B": "B 암 없는 타일만"}
COND_NAMES = {"none": "지우기 없음", "random8": "조직 8장 무작위", "random16": "조직 16장 무작위",
              "cancer_free16": "암 없는 조직 16장", "cancer_only16": "암 타일 16장"}


def load(root) -> dict:
    o = root / "outputs" / "model2_drop" / "debug"
    d = {k: pd.read_csv(o / f"{k}.csv") for k in ("label_sim_slides", "label_sim_summary", "error_by_group", "confusion",
                                                   "oof_features", "pipeline_items", "robust_raw")}
    d["robust"] = robust_summary(d["robust_raw"])
    d["examples"] = dict(np.load(o / "pipeline_examples.npz", allow_pickle=True))
    return d


def plot_label_sim(sm: pd.DataFrame, axes):
    """axes[0]: A, share of draws that erase all cancer tiles / a pattern / change the mask ISUP, per provider x ISUP.
    axes[1]: cancer share among visible tissue tiles before and after (A and B)."""
    a = sm[(sm.kind == "random") & (sm.isup > 0)]
    lab = [f"{p[:3]} {i}" for p, i in zip(a.provider, a.isup)]
    x = np.arange(len(a))
    for j, (col, name, c) in enumerate((("all_cancer_erased", "암 타일 전부 지움", "#C44E52"),
                                        ("pattern_vanished", "패턴 하나 사라짐 (radboud)", "#8172B3"),
                                        ("mask_isup_changed", "마스크 ISUP 바뀜 (radboud)", "#937860"))):
        axes[0].bar(x + (j - 1) * 0.27, 100 * a[col].fillna(0), 0.27, color=c, label=name)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(lab, fontsize=8)
    axes[0].set_ylabel("지우기 한 번 중 비율 (%)")
    axes[0].set_title("A: 라벨과 이미지가 어긋나는 지우기 (600장 표본, 장당 1,000번)", fontsize=10)
    axes[0].legend(fontsize=8)
    for kind, c, name in (("random", COL["A"], "A 후"), ("cancer_free", COL["B"], "B 후")):
        t = sm[(sm.kind == kind) & (sm.isup > 0)]
        axes[1].plot(x, t.cancer_share_after, "o-", color=c, label=name)
    axes[1].plot(x, a.cancer_share_before, "s--", color="gray", label="지우기 전")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(lab, fontsize=8)
    axes[1].set_ylabel("보이는 조직 타일 중 암 타일 비율")
    axes[1].set_title("보이는 조직 중 암 비율 (센터 × ISUP, 마스크 있는 장)", fontsize=10)
    axes[1].legend(fontsize=8)


def plot_robust(t: pd.DataFrame, axes):
    t = t[t.provider == "전체"]
    conds = [c for c in CONDITIONS if c != "none"]
    x = np.arange(len(conds))
    for ax, col, title in ((axes[0], "qwk_drop", "QWK 변화 (지우기 − 지우기 없음)"),
                           (axes[1], "mean_shift", "예측 원값 평균 변화 (지우기 − 지우기 없음)")):
        for j, k in enumerate(NAMES):
            v = t[t.model == k].set_index("cond").loc[conds, col]
            ax.bar(x + (j - 1) * 0.27, v, 0.27, color=COL[k], label=NAMES[k])
        ax.axhline(0, color="gray", lw=1)
        ax.set_xticks(x)
        ax.set_xticklabels([COND_NAMES[c] for c in conds], fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8)


def plot_groups(g: pd.DataFrame, axes):
    """B-F2 and A-F2 QWK difference with 95% intervals per tissue-tile bin and cancer-share bin (all slides)."""
    for ax, by, title in ((axes[0], "tissue_bin", "조직 타일 수 (mode 0)"), (axes[1], "share_bin", "조직 중 암 타일 비율 (마스크 있는 장)")):
        t = g[(g.by == by) & (g.provider == "전체")]
        x = np.arange(len(t))
        for j, a in enumerate(("A", "B")):
            ax.errorbar(x + (j - 0.5) * 0.25, t[f"{a}-F2"], yerr=[t[f"{a}-F2"] - t[f"{a}-F2_lo"], t[f"{a}-F2_hi"] - t[f"{a}-F2"]],
                        fmt="o", color=COL[a], capsize=4, label=f"{a} − final_2")
        ax.axhline(0, color="gray", lw=1, ls="--")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{gv}\n(n={n})" for gv, n in zip(t.group, t.n)], fontsize=8)
        ax.set_xlabel(title)
        ax.set_ylabel("OOF QWK 차이")
        ax.legend(fontsize=8)


def plot_bias(g: pd.DataFrame, axes):
    for ax, pv in zip(axes, ("karolinska", "radboud")):
        t = g[(g.by == "isup") & (g.provider == pv)]
        for k in NAMES:
            ax.plot(t.group.astype(int), t[f"bias_{k}"], "o-", color=COL[k], label=NAMES[k])
        ax.axhline(0, color="gray", lw=1)
        ax.set_xlabel("라벨 ISUP")
        ax.set_ylabel("예측 원값 − 라벨 (평균)")
        ax.set_title(f"ISUP별 예측 치우침, {pv} (fold 0–3 OOF)", fontsize=10)
        ax.legend(fontsize=8)


def plot_confusion_diff(c: pd.DataFrame, axes):
    for ax, (pv, a) in zip(axes, (("karolinska", "A"), ("karolinska", "B"), ("radboud", "A"), ("radboud", "B"))):
        m = {k: c[(c.provider == pv) & (c.model == k)].pivot(index="isup", columns="pred", values="n").values for k in ("F2", a)}
        dlt = m[a] - m["F2"]
        lim = np.abs(dlt).max()
        ax.imshow(dlt, cmap="RdBu_r", vmin=-lim, vmax=lim)
        for i in range(6):
            for j in range(6):
                ax.text(j, i, f"{dlt[i, j]:+d}" if dlt[i, j] else "0", ha="center", va="center", fontsize=8)
        ax.set_xlabel("예측 ISUP")
        ax.set_ylabel("라벨 ISUP")
        ax.set_title(f"{pv}: {a} − final_2 (장수)", fontsize=10)


def plot_pipeline(ex: dict, fig):
    n = len(ex["F2"])
    for i in range(n):
        iid, pv, isup, na, nb, cut = ex["meta"][i]
        for j, k in enumerate(NAMES):
            ax = fig.add_subplot(n, 3, 3 * i + j + 1)
            ax.imshow(255 - ex[k][i])
            extra = "" if k == "F2" else f", {na if k == 'A' else nb}장 지움"
            ax.set_title(f"{NAMES[k]}{extra}" + (f"\n{pv} ISUP {isup} ({str(iid)[:8]}), Cutout {'켬' if cut else '끔'}" if j == 0 else ""),
                         fontsize=8)
            ax.axis("off")
