"""Tile dropout OOF comparison (notebook 25): final_2 (F2), A (random tissue tiles erased), B (only tissue tiles
without cancer erased), on the same OOF slides.

B was trained on folds 0-3 only (fold 4 postponed), so the main comparison is on the validation slides of folds 0-3
(scope "fold 0-3", all three models). A against final_2 on all five folds is kept as a reference (scope "fold 0-4").
All OOFs: fp32, mode 0 + mode 2 average, 12 TTA views, thresholds 0.5 ... 4.5, original train.csv labels, the folds of
a scope pooled and scored once. Intervals: 95% slide bootstrap, 1000 resamples, seed 0, every model scored on the same
resampled slides (paired), as in seg_eval / ensemble.boot_qwk; phash groups are ignored.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from panda_repro import dataset_m2drop as dd
from panda_repro.ensemble import to_grade
from panda_repro.metrics import qwk

NAMES = {"F2": "final_2", "A": "A 무작위 지우기", "B": "B 암 없는 타일만 지우기"}
PAIRS = [("A", "F2"), ("B", "F2"), ("B", "A")]
GROUPS = (None, "karolinska", "radboud")
SETS = (("전체", None), ("남은 장", True), ("제거한 장", False))
SCOPES = {"fold 0-3": ((0, 1, 2, 3), ("F2", "A", "B"), PAIRS), "fold 0-4": ((0, 1, 2, 3, 4), ("F2", "A"), [("A", "F2")])}
COL = {"F2": "#4C72B0", "A": "#DD8452", "B": "#55A868"}


def build(oofs: dict, removed_ids: set, folds) -> pd.DataFrame:
    """One row per OOF slide of the given folds: raw_<key>, pred_<key>; kept = not in the final_2 removal list.
    Raises if the OOFs do not cover exactly the same slides, labels and folds."""
    base = oofs["F2"]
    m = base[base.fold.isin(folds)][["image_id", "fold", "provider", "isup", "probs_raw"]].rename(columns={"probs_raw": "raw_F2"})
    for k, d in oofs.items():
        if k == "F2":
            continue
        d = d[d.fold.isin(folds)]
        n = len(m)
        m = m.merge(d[["image_id", "fold", "isup", "probs_raw"]].rename(
            columns={"probs_raw": f"raw_{k}", "isup": "isup_o", "fold": "fold_o"}), on="image_id", validate="one_to_one")
        if len(m) != n or len(d) != n or not ((m.isup == m.isup_o) & (m.fold == m.fold_o)).all():
            raise ValueError(f"{k} and final_2 OOFs do not cover the same slides, labels and folds")
        m = m.drop(columns=["isup_o", "fold_o"])
    for k in oofs:
        m[f"pred_{k}"] = to_grade(m[f"raw_{k}"])
    return m.assign(kept=~m.image_id.isin(removed_ids)).reset_index(drop=True)


def boot_qwk(d: pd.DataFrame, keys, n: int = 1000, seed: int = 0) -> dict:
    """QWK of each model on the same n resampled slide sets (the resampling does not depend on keys)."""
    rng = np.random.default_rng(seed)
    y, p = d.isup.values, {k: d[f"pred_{k}"].values for k in keys}
    out = {k: np.empty(n) for k in keys}
    for i in range(n):
        idx = rng.integers(0, len(d), len(d))
        for k in keys:
            out[k][i] = qwk(y[idx], p[k][idx], 6)
    return out


def subsets(m: pd.DataFrame):
    for name, kept in SETS:
        d = m if kept is None else m[m.kept == kept]
        for pv in GROUPS:
            yield name, pv or "전체", (d if pv is None else d[d.provider == pv])


def tables(m: pd.DataFrame, scope: str, keys, pairs, n_boot: int = 1000) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(QWK per slide set x provider x model with intervals and error counts, paired differences for pairs)."""
    score, diff = [], []
    for sname, pv, d in subsets(m):
        boot = boot_qwk(d, keys, n_boot)
        q = {k: qwk(d.isup, d[f"pred_{k}"], 6) for k in keys}
        for k in keys:
            err = (d.isup - d[f"pred_{k}"]).abs()
            lo, hi = np.percentile(boot[k], [2.5, 97.5])
            score.append({"scope": scope, "slides": sname, "provider": pv, "key": k, "model": NAMES[k], "n": len(d),
                          "qwk": q[k], "ci_lo": lo, "ci_hi": hi, "accuracy": (err == 0).mean(),
                          "n_err1": int((err == 1).sum()), "n_err2plus": int((err >= 2).sum()),
                          "mae_raw": (d.isup - d[f"raw_{k}"]).abs().mean()})
        for a, b in pairs:
            x = boot[a] - boot[b]
            lo, hi = np.percentile(x, [2.5, 97.5])
            diff.append({"scope": scope, "slides": sname, "provider": pv, "a": NAMES[a], "b": NAMES[b], "key": f"{a}-{b}",
                         "n": len(d), "diff": q[a] - q[b], "ci_lo": lo, "ci_hi": hi,
                         "share_boot_gt0": float((x > 0).mean())})
    return pd.DataFrame(score), pd.DataFrame(diff)


def fold_table(m: pd.DataFrame, keys) -> pd.DataFrame:
    rows = []
    for f, g in m.groupby("fold"):
        for pv in GROUPS:
            d = g if pv is None else g[g.provider == pv]
            rows.append({"fold": f, "provider": pv or "전체", "n": len(d),
                         **{f"qwk_{k}": qwk(d.isup, d[f"pred_{k}"], 6) for k in keys}})
    return pd.DataFrame(rows)


def change_table(m: pd.DataFrame, pairs) -> pd.DataFrame:
    """Slides whose grade changed from b to a: closer to the label, farther, or the same distance (other side)."""
    rows = []
    for a, b in pairs:
        for pv in GROUPS:
            d = m if pv is None else m[m.provider == pv]
            ea, eb = (d[f"pred_{a}"] - d.isup).abs(), (d[f"pred_{b}"] - d.isup).abs()
            ch = d[f"pred_{a}"] != d[f"pred_{b}"]
            rows.append({"key": f"{a}-{b}", "provider": pv or "전체", "n": len(d), "n_changed": int(ch.sum()),
                         "n_closer": int((ch & (ea < eb)).sum()), "n_farther": int((ch & (ea > eb)).sum()),
                         "n_same_dist": int((ch & (ea == eb)).sum()),
                         "raw_corr": float(np.corrcoef(d[f"raw_{a}"], d[f"raw_{b}"])[0, 1]),
                         "mean_raw_diff": float((d[f"raw_{a}"] - d[f"raw_{b}"]).mean())})
    return pd.DataFrame(rows)


def curves(run_fmt: dict, root, folds) -> pd.DataFrame:
    """Per-epoch log.csv; run_fmt: model key -> run directory pattern with {f}."""
    parts = []
    for k, fmt in run_fmt.items():
        for f in folds:
            parts.append(pd.read_csv(root / fmt.format(f=f) / "log.csv").assign(model=k, fold=f))
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------- dropout examples (figure)
def pick_examples(rows: pd.DataFrame, status: pd.Series, cancer0: np.ndarray, picks=(("karolinska", 2), ("karolinska", 4),
                  ("radboud", 2), ("radboud", 4)), n_cancer=(8, 32)) -> list[int]:
    """Cache rows: per (provider, ISUP), the first slide by image_id with a usable mask and n_cancer[0]..n_cancer[1]
    cancer tiles in mode 0."""
    out = []
    nc = (cancer0 == 1).sum(axis=1)
    for pv, g in picks:
        c = rows[(rows.provider == pv) & (rows.isup == g)].sort_values("image_id")
        c = c[(status.loc[c.row].values == "ok") & (nc[c.row] >= n_cancer[0]) & (nc[c.row] <= n_cancer[1])]
        out.append(int(c.row.iloc[0]))
    return out


def make_examples(mm0, cancer0, tissue0, rows: pd.DataFrame, picks: list, seed: int = 0, size: int = 384) -> dict:
    """Mode 0 raw mosaics (downscaled to size) and, per kind, the tiles one choose_drop draw erases (k forced to the
    same draw for A and B: one Generator per slide, SeedSequence([seed, i]), cloned for the two kinds)."""
    imgs, ids, meta, drops = [], [], [], {k: [] for k in dd.KINDS}
    step = mm0.shape[1] // size
    for i, r in enumerate(picks):
        imgs.append(np.asarray(mm0[r])[::step, ::step])
        x = rows[rows.row == r].iloc[0]
        ids.append(x.image_id)
        meta.append((x.provider, int(x.isup)))
        for kind in dd.KINDS:
            rng = np.random.default_rng(np.random.SeedSequence([seed, i]))
            drops[kind].append(dd.choose_drop(kind, cancer0[r], tissue0[r], rng))
    out = {"img": np.stack(imgs), "cancer": np.stack([cancer0[r] for r in picks]),
           "tissue": np.stack([tissue0[r] for r in picks]), "image_id": np.array(ids),
           "provider": np.array([m[0] for m in meta]), "isup": np.array([m[1] for m in meta])}
    for kind in dd.KINDS:
        out[f"drop_{kind}"] = np.array([np.isin(np.arange(64), t) for t in drops[kind]])
    return out


# ---------------------------------------------------------------- notebook 25: loading, tables, figures
def load(root) -> dict:
    o = root / "outputs" / "model2_drop" / "compare"
    d = {k: pd.read_csv(o / f"{k}.csv") for k in ("qwk_table", "diff_table", "qwk_per_fold", "change_table", "curves")}
    d["examples"] = dict(np.load(o / "examples.npz", allow_pickle=True))
    t = root / "outputs" / "tile_cancer"
    d["sample_summary"] = pd.read_csv(t / "drop_sample_summary.csv")
    d["tissue_check"] = pd.read_csv(t / "tissue_criterion_check.csv")
    d["repro"] = {k: __import__("json").loads((root / "outputs" / "model2_drop" / f"drop_{k}_tissue_repro_check_fold0_ep1.json")
                                              .read_text()) for k in dd.KINDS}
    return d


def score_table(q: pd.DataFrame, scope: str, slides: str = "전체") -> pd.DataFrame:
    t = q[(q.scope == scope) & (q.slides == slides)].copy()
    t["QWK [95% 구간]"] = t.apply(lambda x: f"{x.qwk:.4f} [{x.ci_lo:.4f}, {x.ci_hi:.4f}]", axis=1)
    keys = [k for k in NAMES if k in set(t.key)]
    t = t.pivot(index="model", columns="provider", values="QWK [95% 구간]")
    return t.loc[[NAMES[k] for k in keys], ["전체", "karolinska", "radboud"]].rename_axis(index="모델", columns="센터")


def diff_table(df: pd.DataFrame, scope: str) -> pd.DataFrame:
    t = df[df.scope == scope].copy()
    t["차이 [95% 구간]"] = t.apply(lambda x: f"{x['diff']:+.4f} [{x.ci_lo:+.4f}, {x.ci_hi:+.4f}]", axis=1)
    t["비교"] = t.a + " − " + t.b
    return t.pivot_table(index=["slides", "비교"], columns="provider", values="차이 [95% 구간]", aggfunc="first", sort=False)[
        ["전체", "karolinska", "radboud"]].rename_axis(index=["슬라이드", "비교"], columns="센터")


def plot_diffs(df: pd.DataFrame, ax, scope: str = "fold 0-3", slides: str = "전체"):
    t = df[(df.scope == scope) & (df.slides == slides)]
    labels, y = [], 0
    for key in [k for k in ("A-F2", "B-F2", "B-A") if k in set(t.key)]:
        a, b = key.split("-")
        for pv in ("전체", "karolinska", "radboud"):
            x = t[(t.key == key) & (t.provider == pv)].iloc[0]
            ax.errorbar(x["diff"], y, xerr=[[x["diff"] - x.ci_lo], [x.ci_hi - x["diff"]]], fmt="o", color=COL[a],
                        mfc=COL[a] if b == "F2" else "white", capsize=4)
            ax.text(x.ci_hi + 0.0005, y, f"{x['diff']:+.4f}", va="center", fontsize=8)
            labels.append(f"{a} − {b}  {pv} (n={x.n})")
            y += 1
    ax.axvline(0, color="gray", lw=1, ls="--")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("OOF QWK 차이 (점 = 차이, 막대 = paired 부트스트랩 95% 구간)")
    ax.set_title(f"QWK 차이, {scope}, 슬라이드: {slides}", fontsize=10)


def plot_folds(f: pd.DataFrame, axes):
    """axes: one panel per provider group; per-fold OOF QWK of each model."""
    keys = [k for k in NAMES if f"qwk_{k}" in f]
    w = 0.8 / len(keys)
    for ax, pv in zip(axes, ("전체", "karolinska", "radboud")):
        d = f[f.provider == pv]
        for j, k in enumerate(keys):
            ax.bar(d.fold + (j - (len(keys) - 1) / 2) * w, d[f"qwk_{k}"], w, color=COL[k], label=NAMES[k])
        v = d[[f"qwk_{k}" for k in keys]].values
        lo, hi = np.nanmin(v), np.nanmax(v)
        ax.set_ylim(lo - 0.01, hi + 0.006)
        ax.set_xticks(sorted(d.fold))
        ax.set_xlabel("fold")
        ax.set_title(f"fold별 OOF QWK, {pv}", fontsize=10)
    axes[0].set_ylabel("OOF QWK")
    axes[0].legend(fontsize=8, loc="lower left")


def plot_curves(cur: pd.DataFrame, axes):
    """axes: validation QWK, train loss; mean of the folds +- range."""
    for ax, col, title in zip(axes, ("qwk", "train_loss", "val_loss"),
                              ("검증 QWK (mode 0, TTA 없음, 노이즈 제거 후 검증 장)", "학습 손실 (BCE, 증강 포함)", "검증 손실 (BCE)")):
        for k in NAMES:
            g = cur[cur.model == k].groupby("epoch")[col]
            ax.plot(g.mean().index, g.mean(), color=COL[k], label=NAMES[k])
            ax.fill_between(g.mean().index, g.min(), g.max(), color=COL[k], alpha=0.15)
        ax.set_xlabel("epoch")
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8)
    axes[0].set_ylim(0.8, 0.96)


def _grid(ax, flags, color, lw, size, hatch=None):
    t = size / 8
    for k in np.flatnonzero(flags):
        r, c = k % 8, k // 8
        ax.add_patch(__import__("matplotlib.patches", fromlist=["Rectangle"]).Rectangle(
            (c * t + lw / 2, r * t + lw / 2), t - lw, t - lw, fill=False, ec=color, lw=lw, hatch=hatch))


def plot_examples(ex: dict, fig):
    """Rows: example slides; columns: original with cancer tiles (red) and background tiles (grey), A, B (erased = white,
    blue outline)."""
    n = len(ex["img"])
    size = ex["img"].shape[1]
    for i in range(n):
        for j, (title, key) in enumerate((("원본 (빨강 = 암 타일, 회색 = 배경 타일)", None), ("A 무작위", "drop_random"),
                                          ("B 암 없는 타일만", "drop_cancer_free"))):
            ax = fig.add_subplot(n, 3, 3 * i + j + 1)
            img = ex["img"][i].copy()
            if key is not None:
                img = dd.erase(img, np.flatnonzero(ex[key][i]), 255)
            ax.imshow(img)
            _grid(ax, ex["cancer"][i] == 1, "red", 1.2, size)
            if key is None:
                _grid(ax, ex["tissue"][i] == 0, "#999999", 1.2, size)
            else:
                _grid(ax, ex[key][i], "#1f5fbf", 2.0, size)
                ax.set_title(f"{title}: {int(ex[key][i].sum())}장 지움, 그중 암 {int((ex[key][i] & (ex['cancer'][i] == 1)).sum())}장",
                             fontsize=9)
            if key is None:
                ax.set_title(f"{ex['provider'][i]} ISUP {ex['isup'][i]} ({str(ex['image_id'][i])[:8]})\n"
                             f"암 {int((ex['cancer'][i] == 1).sum())} / 조직 {int(ex['tissue'][i].sum())} 타일", fontsize=9)
            ax.axis("off")
