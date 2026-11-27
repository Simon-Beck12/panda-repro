"""Evaluation metrics."""

from __future__ import annotations

import numpy as np


def qwk(y_true, y_pred, n_classes: int | None = None) -> float:
    """Quadratic weighted kappa for integer labels 0..n_classes-1."""
    a = np.asarray(y_true, dtype=int)
    b = np.asarray(y_pred, dtype=int)
    n = n_classes or int(max(a.max(), b.max())) + 1
    o = np.zeros((n, n))
    np.add.at(o, (a, b), 1)
    i, j = np.indices((n, n))
    w = (i - j) ** 2 / (n - 1) ** 2
    e = np.outer(o.sum(1), o.sum(0)) / o.sum()
    den = (w * e).sum()
    return 1.0 if den == 0 else float(1 - (w * o).sum() / den)
