"""C1 (Model 1 retrained without the noise-removal list) vs C0 scoring.

(a) C1 on the kept slides (10,615 - removed)
(b) C1 on all 10,615 slides, removed slides scored with their original labels
(c) C0 OOF on the kept slides (no retraining, just re-scored)
Each for all slides, karolinska and radboud. Predictions: epoch-20 model, mode 0, no TTA, rounded sigmoid sum.
"""

from __future__ import annotations

import pandas as pd

from panda_repro.metrics import qwk


def qwk_abc(c1_all: pd.DataFrame, c0_oof: pd.DataFrame, removed_ids: set) -> pd.DataFrame:
    c1_all = c1_all.assign(removed=c1_all.image_id.isin(removed_ids))
    c0 = c0_oof.assign(removed=c0_oof.image_id.isin(removed_ids))
    sets = {"(a) C1, 남은 슬라이드": c1_all[~c1_all.removed],
            "(b) C1, 전체 10,615장": c1_all,
            "(c) C0, 남은 슬라이드": c0[~c0.removed]}
    rows = []
    for name, d in sets.items():
        r = {"평가": name, "n": len(d), "전체": qwk(d.isup, d.pred, 6)}
        for pv in ("karolinska", "radboud"):
            dp = d[d.provider == pv]
            r[pv] = qwk(dp.isup, dp.pred, 6)
        rows.append(r)
    return pd.DataFrame(rows)
