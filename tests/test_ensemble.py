import numpy as np
import pandas as pd
import pytest

from panda_repro.ensemble import NAMES, build, error_corr, tables, to_grade


def _oof(noise, n=200, seed=0):
    rng = np.random.default_rng(1)
    isup = rng.integers(0, 6, n)
    r = np.random.default_rng(seed)
    return pd.DataFrame({"image_id": [f"s{i}" for i in range(n)], "fold": np.arange(n) % 5,
                         "provider": np.where(np.arange(n) % 2, "radboud", "karolinska"), "isup": isup,
                         "probs_raw": np.clip(isup + r.normal(0, noise, n), 0, 5)})


def test_to_grade_thresholds():
    assert to_grade([0.49, 0.5, 1.49, 1.5, 4.49, 4.5, 5.0]).tolist() == [0, 1, 1, 2, 4, 5, 5]


def test_average_is_by_image_id():
    c0, c1, f2 = _oof(.5, seed=2), _oof(.5, seed=3), _oof(.5, seed=4)
    m = build(c0.sample(frac=1, random_state=0), c1.sample(frac=1, random_state=1), f2)
    assert np.allclose(m.raw_A, (c1.probs_raw + f2.probs_raw) / 2)
    assert np.allclose(m.raw_B, (c0.probs_raw + f2.probs_raw) / 2)
    with pytest.raises(ValueError):
        build(c0.iloc[1:], c1, f2)
    with pytest.raises(ValueError):
        build(c0, c1.assign(fold=0), f2)


def test_tables_shape_and_counts():
    m = build(_oof(.7, seed=2), _oof(.7, seed=3), _oof(.7, seed=4))
    score, diff = tables(m, n_boot=50)
    assert len(score) == 3 * len(NAMES) and len(diff) == 18
    assert ((score.ci_lo <= score.qwk) & (score.qwk <= score.ci_hi)).all()
    assert np.allclose(score.n * (1 - score.accuracy), score.n_err1 + score.n_err2plus)


def test_error_corr_is_one_for_identical_errors():
    c0, f2 = _oof(.5, seed=2), _oof(.5, seed=4)
    t = error_corr(build(c0, f2, f2))
    assert np.allclose(t.corr_C1_F2, 1) and (t.corr_C0_F2 < 0.9).all()
