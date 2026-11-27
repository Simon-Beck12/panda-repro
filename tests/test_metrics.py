import numpy as np
import pytest
from sklearn.metrics import cohen_kappa_score

from panda_repro.metrics import qwk


@pytest.mark.parametrize("seed", range(20))
def test_qwk_matches_sklearn_quadratic_random(seed):
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 6, 500)
    b = np.clip(a + rng.integers(-2, 3, 500), 0, 5)
    assert qwk(a, b) == pytest.approx(cohen_kappa_score(a, b, weights="quadratic"), abs=1e-12)


def test_qwk_edge_cases():
    a = np.array([0, 1, 2, 3, 4, 5])
    assert qwk(a, a) == pytest.approx(1.0)
    assert qwk(a, a[::-1]) == pytest.approx(cohen_kappa_score(a, a[::-1], weights="quadratic"))
    # a class missing from both lists
    b = np.array([0, 0, 2, 2, 5, 5])
    assert qwk(a, b) == pytest.approx(cohen_kappa_score(a, b, weights="quadratic"))
