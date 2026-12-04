import numpy as np
import pandas as pd

from panda_repro import seg_eval as se
from panda_repro.metrics import qwk


def _oofs(n=60, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 6, n)
    base = pd.DataFrame({"image_id": [f"s{i}" for i in range(n)], "fold": np.arange(n) % 5,
                         "provider": np.where(np.arange(n) % 2, "radboud", "karolinska"), "isup": y})
    mk = lambda noise: base.assign(probs_raw=np.clip(y + rng.normal(0, noise, n), 0, 5))
    return mk(0.6), mk(0.7), mk(0.5)          # c1, f2, s


def test_build_ensembles_and_grades():
    c1, f2, s = _oofs()
    m = se.build(c1, f2, s, removed_ids={"s0", "s1"})
    assert np.allclose(m.raw_AS, 0.5 * m.raw_C1 + 0.5 * m.raw_S) and np.allclose(m.raw_A, 0.5 * m.raw_C1 + 0.5 * m.raw_F2)
    assert (m.pred_S == (m.raw_S.values[:, None] >= [0.5, 1.5, 2.5, 3.5, 4.5]).sum(1)).all()
    assert (~m.kept).sum() == 2
    bad = s.assign(isup=(s.isup + 1) % 6)
    try:
        se.build(c1, f2, bad, set())
        raise AssertionError("label mismatch not caught")
    except ValueError:
        pass


def test_tables_point_values_and_paired_bootstrap():
    c1, f2, s = _oofs()
    m = se.build(c1, f2, s, set())
    score, diff = se.tables(m, n_boot=50)
    r = score[(score.slides == "전체") & (score.provider == "전체") & (score.key == "S")].iloc[0]
    assert np.isclose(r.qwk, qwk(m.isup, m.pred_S, 6))
    d = diff[(diff.slides == "전체") & (diff.provider == "전체") & (diff.key == "S-F2")].iloc[0]
    assert np.isclose(d["diff"], qwk(m.isup, m.pred_S, 6) - qwk(m.isup, m.pred_F2, 6)) and d.ci_lo <= d.ci_hi
    boot = se.boot_qwk(m, 50)
    assert np.allclose(boot["S"] - boot["F2"], se.boot_qwk(m, 50)["S"] - se.boot_qwk(m, 50)["F2"])   # seeded


def test_seg_confusion_ignores_255():
    t = np.array([[[0, 1, 2, 255]]], np.uint8)
    p = np.array([[[0, 2, 2, 1]]], np.uint8)
    c = se.seg_confusion(t, p)
    assert c.sum() == 3 and c[0, 0] == 1 and c[1, 2] == 1 and c[2, 2] == 1
