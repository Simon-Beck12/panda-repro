"""final_2 + segmentation auxiliary output (S) against final_2 (F2) on the same OOF slides, and ensemble (a) with
final_2 replaced by S.

All OOFs: fp32, mode 0 + mode 2 average, 12 TTA views, thresholds 0.5 ... 4.5, original train.csv labels, five folds
pooled and scored once. Ensembles as in ensemble.py: 0.5 * C1 raw + 0.5 * Model 2 raw, same thresholds.
Intervals: 95% slide bootstrap, 1000 resamples, seed 0; every model is scored on the same resampled slides (paired),
as in ensemble.boot_qwk; phash groups are ignored.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from panda_repro.ensemble import to_grade
from panda_repro.metrics import qwk

GROUPS = (None, "karolinska", "radboud")
NAMES = {"F2": "final_2", "S": "final_2 + 분할 보조", "C1": "C1 (Model 1, 440장 제거)",
         "A": "(a) C1 + final_2", "AS": "(a') C1 + final_2 분할 보조"}
PAIRS = [("S", "F2"), ("AS", "A"), ("AS", "S"), ("AS", "C1")]
SETS = (("전체", None), ("남은 장", True), ("제거한 장", False))


def build(c1: pd.DataFrame, f2: pd.DataFrame, s: pd.DataFrame, removed_ids: set) -> pd.DataFrame:
    """One row per slide: raw_<key>, pred_<key> for NAMES; kept = not in the final_2 removal list."""
    m = f2[["image_id", "fold", "provider", "isup", "probs_raw"]].rename(columns={"probs_raw": "raw_F2"})
    for k, d in (("S", s), ("C1", c1)):
        m = m.merge(d[["image_id", "fold", "isup", "probs_raw"]].rename(
            columns={"probs_raw": f"raw_{k}", "isup": "isup_o", "fold": "fold_o"}), on="image_id", validate="one_to_one")
        if len(m) != len(f2) or len(d) != len(f2) or not ((m.isup == m.isup_o) & (m.fold == m.fold_o)).all():
            raise ValueError(f"{k} and final_2 OOFs do not cover the same slides, labels and folds")
        m = m.drop(columns=["isup_o", "fold_o"])
    m["raw_A"] = 0.5 * m.raw_C1 + 0.5 * m.raw_F2
    m["raw_AS"] = 0.5 * m.raw_C1 + 0.5 * m.raw_S
    for k in NAMES:
        m[f"pred_{k}"] = to_grade(m[f"raw_{k}"])
    return m.assign(kept=~m.image_id.isin(removed_ids))


def boot_qwk(d: pd.DataFrame, n: int = 1000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    y, p = d.isup.values, {k: d[f"pred_{k}"].values for k in NAMES}
    out = {k: np.empty(n) for k in NAMES}
    for i in range(n):
        idx = rng.integers(0, len(d), len(d))
        for k in NAMES:
            out[k][i] = qwk(y[idx], p[k][idx], 6)
    return out


def subsets(m: pd.DataFrame):
    for name, kept in SETS:
        d = m if kept is None else m[m.kept == kept]
        for pv in GROUPS:
            yield name, pv or "전체", (d if pv is None else d[d.provider == pv])


def tables(m: pd.DataFrame, n_boot: int = 1000) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(QWK per slide set x provider x model with intervals and error counts, paired differences for PAIRS)."""
    score, diff = [], []
    for sname, pv, d in subsets(m):
        boot = boot_qwk(d, n_boot)
        q = {k: qwk(d.isup, d[f"pred_{k}"], 6) for k in NAMES}
        for k, name in NAMES.items():
            err = (d.isup - d[f"pred_{k}"]).abs()
            lo, hi = np.percentile(boot[k], [2.5, 97.5])
            score.append({"slides": sname, "provider": pv, "key": k, "model": name, "n": len(d), "qwk": q[k],
                          "ci_lo": lo, "ci_hi": hi, "accuracy": (err == 0).mean(), "n_err1": int((err == 1).sum()),
                          "n_err2plus": int((err >= 2).sum()), "mae_raw": (d.isup - d[f"raw_{k}"]).abs().mean()})
        for a, b in PAIRS:
            x = boot[a] - boot[b]
            lo, hi = np.percentile(x, [2.5, 97.5])
            diff.append({"slides": sname, "provider": pv, "a": NAMES[a], "b": NAMES[b], "key": f"{a}-{b}", "n": len(d),
                         "diff": q[a] - q[b], "ci_lo": lo, "ci_hi": hi, "share_boot_gt0": float((x > 0).mean())})
    return pd.DataFrame(score), pd.DataFrame(diff)


def fold_table(m: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for f, g in m.groupby("fold"):
        for pv in GROUPS:
            d = g if pv is None else g[g.provider == pv]
            q = {k: qwk(d.isup, d[f"pred_{k}"], 6) for k in ("F2", "S")}
            rows.append({"fold": f, "provider": pv or "전체", "n": len(d), "qwk_F2": q["F2"], "qwk_S": q["S"],
                         "diff": q["S"] - q["F2"]})
    return pd.DataFrame(rows)


def change_table(m: pd.DataFrame) -> pd.DataFrame:
    """Slides whose grade changed from F2 to S: closer to the label, farther, or the same distance (other side)."""
    rows = []
    for pv in GROUPS:
        d = m if pv is None else m[m.provider == pv]
        e2, es = (d.pred_F2 - d.isup).abs(), (d.pred_S - d.isup).abs()
        ch = d.pred_F2 != d.pred_S
        rows.append({"provider": pv or "전체", "n": len(d), "n_changed": int(ch.sum()),
                     "n_closer": int((ch & (es < e2)).sum()), "n_farther": int((ch & (es > e2)).sum()),
                     "n_same_dist": int((ch & (es == e2)).sum()),
                     "raw_corr": float(np.corrcoef(d.raw_F2, d.raw_S)[0, 1]),
                     "mean_raw_S_minus_F2": float((d.raw_S - d.raw_F2).mean())})
    return pd.DataFrame(rows)


def curves(run_fmt: dict, root) -> pd.DataFrame:
    """Per-epoch log.csv of every fold; run_fmt: model key -> run directory pattern with {f}."""
    parts = []
    for k, fmt in run_fmt.items():
        for f in range(5):
            d = pd.read_csv(root / fmt.format(f=f) / "log.csv")
            parts.append(d.assign(model=k, fold=f))
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------- the segmentation head itself (supplementary check)
def predict_seg(model, cache_dir, va: pd.DataFrame, device, batch: int = 4):
    """Validation slides, mode 0, no TTA, fp32, no augmentation. Returns (target, pred, p_cancer, thumbs):
    target = mask48 mode 0 with tissue-without-mask cells set to IGNORE (no Cutout at validation), pred = argmax of the
    slide's center head, p_cancer = softmax cancer probability, thumbs = 256 x 256 raw RGB mosaics (uint8)."""
    import torch

    from panda_repro import dataset_m2seg as ds
    from panda_repro.dataset_m2 import open_cache

    cache, m48 = open_cache(cache_dir, 0), ds.open_mask48(cache_dir, 0)
    n = len(va)
    target = np.empty((n, ds.SEG, ds.SEG), np.uint8)
    pred = np.empty_like(target)
    pc = np.empty((n, ds.SEG, ds.SEG), np.float16)
    thumbs = np.empty((n, 256, 256, 3), np.uint8)
    rows, centers = va.row.values, va.provider.map(ds.CENTER).values
    with torch.no_grad():
        for s in range(0, n, batch):
            raw = np.stack([np.asarray(cache[int(r)]) for r in rows[s:s + batch]])
            inv = 255 - raw
            for j, r in enumerate(rows[s:s + batch]):
                target[s + j] = ds.ignore_tissue_without_mask(np.asarray(m48[int(r)]), inv[j])
                thumbs[s + j] = raw[j].reshape(256, 6, 256, 6, 3).mean(axis=(1, 3)).astype(np.uint8)
            x = torch.from_numpy(inv).to(device).float().div_(255.0).permute(0, 3, 1, 2).contiguous()
            c = torch.from_numpy(centers[s:s + batch]).to(device)
            _, seg = model(x, c)
            p = torch.softmax(seg.float(), dim=1)
            pred[s:s + batch] = p.argmax(1).cpu().numpy()
            pc[s:s + batch] = p[:, 2].cpu().numpy()
    return target, pred, pc, thumbs


def seg_confusion(target: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """3 x 3 counts (rows = mask class, columns = predicted class) over cells != IGNORE."""
    keep = target != 255
    return np.bincount(target[keep].astype(int) * 3 + pred[keep].astype(int), minlength=9).reshape(3, 3)


def slide_seg_table(va: pd.DataFrame, target: np.ndarray, pred: np.ndarray) -> pd.DataFrame:
    """Per slide: predicted benign / cancer cells (all cells) and mask counts (cells != IGNORE)."""
    keep = target != 255
    return va[["image_id", "fold", "provider", "isup", "gleason_score"]].assign(
        has_mask=keep.any(axis=(1, 2)),
        pred_benign=(pred == 1).sum(axis=(1, 2)), pred_cancer=(pred == 2).sum(axis=(1, 2)),
        mask_benign=((target == 1) & keep).sum(axis=(1, 2)), mask_cancer=((target == 2) & keep).sum(axis=(1, 2)),
        cells_counted=keep.sum(axis=(1, 2)),
        cells_agree=((target == pred) & keep).sum(axis=(1, 2))).reset_index(drop=True)


def pick_seg_examples(t: pd.DataFrame, grades=(0, 3, 5)) -> list[int]:
    """Row positions in t: per center and ISUP grade, the first slide (by image_id) that has a mask."""
    out = []
    for pv in ("radboud", "karolinska"):
        for g in grades:
            d = t[(t.provider == pv) & (t.isup == g) & t.has_mask].sort_values("image_id")
            if len(d):
                out.append(int(d.index[0]))
    return out


# ---------------------------------------------------------------- notebook 24: loading, tables, figures
CLASSES = ("background", "benign", "cancer")
COL = {"F2": "#4C72B0", "S": "#C44E52", "A": "#8172B3", "AS": "#DD8452", "C1": "#55A868"}


def load(root) -> dict:
    o = root / "outputs" / "model2_seg"
    r = lambda n: pd.read_csv(o / n)
    d = {k: r(f"{k}.csv") for k in ("qwk_table", "diff_table", "qwk_per_fold", "change_table", "curves",
                                     "seg_head_confusion", "seg_head_slides")}
    d["examples"] = dict(np.load(o / "seg_head_examples.npz", allow_pickle=True))
    d["repro"] = __import__("json").loads((o / "seg_repro_check_fold0_ep1.json").read_text())
    d["oof_compare"] = r("oof_compare.csv")
    return d


def main_score_table(q: pd.DataFrame, slides: str = "전체") -> pd.DataFrame:
    t = q[q.slides == slides].copy()
    t["QWK [95% 구간]"] = t.apply(lambda x: f"{x.qwk:.4f} [{x.ci_lo:.4f}, {x.ci_hi:.4f}]", axis=1)
    t = t.pivot(index="model", columns="provider", values="QWK [95% 구간]")
    return t.loc[[NAMES[k] for k in NAMES], ["전체", "karolinska", "radboud"]].rename_axis(index="모델", columns="센터")


def main_diff_table(df: pd.DataFrame, keys=("S-F2", "AS-A")) -> pd.DataFrame:
    t = df[df.key.isin(keys)].copy()
    t["차이 [95% 구간]"] = t.apply(lambda x: f"{x['diff']:+.4f} [{x.ci_lo:+.4f}, {x.ci_hi:+.4f}]", axis=1)
    t["비교"] = t.a + " − " + t.b
    return t.pivot_table(index=["slides", "비교"], columns="provider", values="차이 [95% 구간]", aggfunc="first", sort=False)[
        ["전체", "karolinska", "radboud"]].rename_axis(index=["슬라이드", "비교"], columns="센터")


def seg_metrics_table(c: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for pv, g in c.groupby("provider"):
        m = g.pivot_table(index="mask", columns="pred", values="cells", aggfunc="sum").loc[list(CLASSES), list(CLASSES)].values
        for i, k in enumerate(CLASSES):
            rows.append({"센터": pv, "클래스": k, "마스크 칸 수": int(m[i].sum()), "재현율": m[i, i] / m[i].sum(),
                         "정밀도": m[i, i] / m[:, i].sum()})
    return pd.DataFrame(rows).round(3)


def plot_diffs(df: pd.DataFrame, ax, slides: str = "전체"):
    t = df[(df.slides == slides) & df.key.isin(["S-F2", "AS-A"])]
    labels, y = [], 0
    for key, name in (("S-F2", "분할 보조 − final_2"), ("AS-A", "(a') − (a)")):
        for pv in ("전체", "karolinska", "radboud"):
            x = t[(t.key == key) & (t.provider == pv)].iloc[0]
            c = COL["S"] if key == "S-F2" else COL["AS"]
            ax.errorbar(x["diff"], y, xerr=[[x["diff"] - x.ci_lo], [x.ci_hi - x["diff"]]], fmt="o", color=c, capsize=4)
            ax.text(x.ci_hi + 0.0005, y, f"{x['diff']:+.4f}", va="center", fontsize=8)
            labels.append(f"{name}\n{pv} (n={x.n})")
            y += 1
    ax.axvline(0, color="gray", lw=1, ls="--")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("OOF QWK 차이 (점 = 차이, 막대 = paired 부트스트랩 95% 구간)")
    ax.set_title(f"QWK 차이, 슬라이드: {slides}")


def plot_folds(f: pd.DataFrame, ax):
    w = 0.27
    for j, pv in enumerate(("전체", "karolinska", "radboud")):
        d = f[f.provider == pv]
        ax.bar(d.fold + (j - 1) * w, d["diff"], w, label=pv, color=("#777777", "#DD8452", "#4C72B0")[j])
    ax.axhline(0, color="gray", lw=1)
    ax.set_xticks(range(5))
    ax.set_xlabel("fold")
    ax.set_ylabel("QWK(분할 보조) − QWK(final_2)")
    ax.set_title("fold별 OOF QWK 차이")
    ax.legend(fontsize=8)


def plot_curves(cur: pd.DataFrame, axes):
    """axes: 3 panels: validation QWK, train classification loss, train seg loss (S only); mean of 5 folds +- range."""
    cur = cur.assign(cls=cur.train_cls_loss.fillna(cur.train_loss))
    for ax, col, title in zip(axes, ("qwk", "cls", "train_seg_loss"),
                              ("검증 QWK (mode 0, TTA 없음, 노이즈 제거 후 검증 장)", "학습 분류 손실 (BCE)", "학습 분할 손실 (CE, 분할 보조만)")):
        for k, name in (("F2", "final_2"), ("S", "분할 보조")):
            g = cur[cur.model == k].groupby("epoch")[col]
            if g.mean().isna().all():
                continue
            ax.plot(g.mean().index, g.mean(), color=COL[k], label=name)
            ax.fill_between(g.mean().index, g.min(), g.max(), color=COL[k], alpha=0.2)
        ax.set_xlabel("epoch")
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8)
    axes[0].set_ylim(0.8, 0.96)


def plot_seg_confusion(c: pd.DataFrame, axes):
    for ax, (pv, g) in zip(axes, c.groupby("provider")):
        m = g.pivot_table(index="mask", columns="pred", values="cells", aggfunc="sum").loc[list(CLASSES), list(CLASSES)].values
        r = m / m.sum(1, keepdims=True)
        ax.imshow(r, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{r[i, j]:.3f}\n({m[i, j]:,})", ha="center", va="center", fontsize=8,
                        color="white" if r[i, j] > 0.6 else "black")
        ax.set_xticks(range(3), CLASSES)
        ax.set_yticks(range(3), CLASSES)
        ax.set_xlabel("예측 칸")
        ax.set_ylabel("마스크 칸")
        ax.set_title(f"{pv}: 칸 혼동행렬 (행 기준 비율)", fontsize=10)


def plot_cancer_frac(s: pd.DataFrame, axes):
    s = s.assign(frac=s.pred_cancer / (s.pred_benign + s.pred_cancer).clip(lower=1))
    for ax, pv in zip(axes, ("radboud", "karolinska")):
        d = s[s.provider == pv]
        ax.boxplot([d[d.isup == g].frac for g in range(6)], showfliers=False)
        ax.set_xticks(range(1, 7), range(6))
        ax.set_xlabel("라벨 ISUP")
        ax.set_ylabel("예측 암 칸 / 예측 조직 칸")
        ax.set_title(f"{pv}: 슬라이드별 예측 암 비율 (n={len(d)}, 마스크 없는 장 포함)", fontsize=10)


def plot_seg_examples(ex: dict, fig):
    """Per example: mosaic | mask (ignored cells grey) | predicted classes | cancer probability."""
    import cv2

    from panda_repro import aug_mask_viz as av
    n = len(ex["image_id"])
    axes = fig.subplots(n, 4)
    for i in range(n):
        img = ex["thumb"][i]
        up = lambda m: cv2.resize(m, (256, 256), interpolation=cv2.INTER_NEAREST)
        t = ex["target"][i]
        tm = av.overlay(img, up(np.where(t == 255, 0, t)))
        ig = up((t == 255).astype(np.uint8)) > 0
        tm[ig] = (tm[ig] * 0.4 + 120).astype(np.uint8)
        av._show(axes[i, 0], img, f"{ex['provider'][i]} ISUP {ex['isup'][i]} {str(ex['image_id'][i])[:8]}")
        av._show(axes[i, 1], tm, "정답 지도 (회색 = ignore)")
        av._show(axes[i, 2], av.overlay(img, up(ex["pred"][i])), "예측 칸")
        av._show(axes[i, 3], ex["p_cancer"][i].astype(np.float32), "암 확률 (0~1)")
        axes[i, 3].images[-1].set_cmap("magma")
        axes[i, 3].images[-1].set_clim(0, 1)
