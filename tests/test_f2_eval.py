import numpy as np
import pandas as pd
import pytest

from panda_repro.f2_eval import kept_by, main_table, merge_oofs


def _oofs(n=60):
    rng = np.random.default_rng(0)
    isup = rng.integers(0, 6, n)
    base = pd.DataFrame({"image_id": [f"s{i}" for i in range(n)], "fold": np.arange(n) % 5,
                         "provider": np.where(np.arange(n) % 2, "radboud", "karolinska"), "isup": isup})
    f1 = base.assign(probs_raw=isup.astype(float), pred=isup)
    f2 = base.assign(probs_raw=np.clip(isup + 1.0, 0, 5), pred=np.clip(isup + 1, 0, 5))
    return f1, f2


def test_merge_is_by_id_and_rejects_different_slides():
    f1, f2 = _oofs()
    m = merge_oofs(f1, f2.sample(frac=1, random_state=1), {"s0"})
    assert len(m) == 60 and m.kept.sum() == 59
    assert (m.pred_2.values == f2.pred.values).all()
    with pytest.raises(ValueError):
        merge_oofs(f1, f2.iloc[1:], set())
    with pytest.raises(ValueError):
        merge_oofs(f1, f2.assign(isup=(f2.isup + 1) % 6), set())


def test_main_table_sizes_and_sign():
    f1, f2 = _oofs()
    t = main_table(merge_oofs(f1, f2, {f"s{i}" for i in range(20)}))
    assert t.n.tolist() == [60, 30, 30, 40, 20, 20, 20, 10, 10]
    assert (t.qwk_final1 == 1).all() and (t["diff"] < 0).all()
    assert ((t.ci_lo <= t["diff"]) & (t["diff"] <= t.ci_hi)).all()


def test_kept_by_uses_provider_grade_thresholds():
    f1, f2 = _oofs()
    m = merge_oofs(f1, f2, set())
    k = kept_by(m, f1.assign(v=f1.isup + 0.9), "v")
    grade_ends = m.isup.isin([0, 5])
    assert set(k.image_id) == set(m.image_id[(m.provider == "karolinska") | grade_ends])
