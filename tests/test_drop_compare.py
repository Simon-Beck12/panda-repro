import numpy as np
import pandas as pd

from panda_repro import drop_compare as dc
from panda_repro.metrics import qwk


def _oofs(n=100, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 6, n)
    base = pd.DataFrame({"image_id": [f"s{i}" for i in range(n)], "fold": np.arange(n) % 5,
                         "provider": np.where(np.arange(n) % 2, "radboud", "karolinska"), "isup": y})
    mk = lambda noise: base.assign(probs_raw=np.clip(y + rng.normal(0, noise, n), 0, 5))
    f2, a, b = mk(0.6), mk(0.7), mk(0.5)
    return f2, a, b[b.fold < 4]                      # B: folds 0-3 only


def test_build_restricts_to_folds_and_checks_slides():
    f2, a, b = _oofs()
    m = dc.build({"F2": f2, "A": a, "B": b}, {"s0", "s1"}, (0, 1, 2, 3))
    assert len(m) == len(b) and set(m.fold) == {0, 1, 2, 3} and (~m.kept).sum() == 2
    assert (m.pred_B == (m.raw_B.values[:, None] >= [0.5, 1.5, 2.5, 3.5, 4.5]).sum(1)).all()
    for bad in (b.iloc[1:], b.assign(isup=(b.isup + 1) % 6)):           # missing slide, other labels
        try:
            dc.build({"F2": f2, "B": bad}, set(), (0, 1, 2, 3))
            raise AssertionError("mismatch not caught")
        except ValueError:
            pass
    try:
        dc.build({"F2": f2, "B": b}, set(), (0, 1, 2, 3, 4))            # B has no fold 4
        raise AssertionError("missing fold not caught")
    except ValueError:
        pass


def test_tables_and_paired_bootstrap():
    f2, a, b = _oofs()
    m = dc.build({"F2": f2, "A": a, "B": b}, set(), (0, 1, 2, 3))
    score, diff = dc.tables(m, "fold 0-3", ("F2", "A", "B"), dc.PAIRS, n_boot=50)
    d = diff[(diff.slides == "전체") & (diff.provider == "전체") & (diff.key == "B-A")].iloc[0]
    assert np.isclose(d["diff"], qwk(m.isup, m.pred_B, 6) - qwk(m.isup, m.pred_A, 6)) and d.ci_lo <= d.ci_hi
    # the resampled slides do not depend on which models are scored
    assert np.allclose(dc.boot_qwk(m, ("F2", "B"), 30)["B"], dc.boot_qwk(m, ("F2", "A", "B"), 30)["B"])
    f = dc.fold_table(m, ("F2", "B"))
    r = f[(f.fold == 2) & (f.provider == "radboud")].iloc[0]
    g = m[(m.fold == 2) & (m.provider == "radboud")]
    assert np.isclose(r.qwk_B, qwk(g.isup, g.pred_B, 6))
