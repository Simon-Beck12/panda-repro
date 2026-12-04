"""Tile dropout checks and figures (notebook 25): simulated dropout on the notebook 23 600-slide sample."""

from __future__ import annotations

import numpy as np
import pandas as pd

from panda_repro import dataset_m2drop as dd


def simulate(kind: str, cancer_row, tissue_row, n: int, rng: np.random.Generator) -> np.ndarray:
    """(n, 64) bool: tiles erased in n independent draws of choose_drop."""
    out = np.zeros((n, 64), bool)
    for i in range(n):
        out[i, dd.choose_drop(kind, cancer_row, tissue_row, rng)] = True
    return out


def sample_stats(sample: pd.DataFrame, cancer: np.ndarray, tissue: np.ndarray, bg_mask: np.ndarray, bg_img: np.ndarray,
                 n: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Per slide x kind: mean erased tiles, erased cancer / background tiles (mask rule; image rule for reference).
    bg_mask: (N, 64) background by the notebook 23 mask rule (image rule for slides without a mask);
    bg_img: (N, 64) raw RGB tile mean >= 240. One Generator per slide and kind (SeedSequence([seed, slide, kind]))."""
    rows = []
    for i, r in enumerate(sample.itertuples()):
        for j, kind in enumerate(dd.KINDS):
            rng = np.random.default_rng(np.random.SeedSequence([seed, i, j]))
            e = simulate(kind, cancer[i], tissue[i], n, rng)
            cnt = e.sum(axis=1)
            rows.append({"image_id": r.image_id, "provider": r.provider, "isup": r.isup, "kind": kind,
                         "has_mask": bool((cancer[i] != dd.NO_MASK).any()), "n_tissue": int(tissue[i].sum()),
                         "n_candidates": len(dd.drop_candidates(kind, cancer[i], tissue[i])),
                         "mean_erased": cnt.mean(), "erased_total": int(cnt.sum()),
                         "erased_bg_mask": int((e & bg_mask[i]).sum()), "erased_bg_img": int((e & bg_img[i]).sum()),
                         "erased_cancer": int((e & (cancer[i] == 1)).sum())})
    return pd.DataFrame(rows)


def summary(st: pd.DataFrame) -> pd.DataFrame:
    g = st.groupby(["kind", "provider"])
    t = pd.DataFrame({"slides": g.size(), "mean_erased": g.mean_erased.mean(),
                      "bg_share_mask_rule": g.erased_bg_mask.sum() / g.erased_total.sum(),
                      "bg_share_image_rule": g.erased_bg_img.sum() / g.erased_total.sum(),
                      "cancer_share": g.erased_cancer.sum() / g.erased_total.sum(),
                      "slides_fewer_than_16_candidates": g.n_candidates.apply(lambda v: int((v < 16).sum()))})
    a = st.groupby("kind")
    t2 = pd.DataFrame({"slides": a.size(), "mean_erased": a.mean_erased.mean(),
                       "bg_share_mask_rule": a.erased_bg_mask.sum() / a.erased_total.sum(),
                       "bg_share_image_rule": a.erased_bg_img.sum() / a.erased_total.sum(),
                       "cancer_share": a.erased_cancer.sum() / a.erased_total.sum(),
                       "slides_fewer_than_16_candidates": a.n_candidates.apply(lambda v: int((v < 16).sum()))})
    t2["provider"] = "전체"
    return pd.concat([t.reset_index(), t2.reset_index()], ignore_index=True)
