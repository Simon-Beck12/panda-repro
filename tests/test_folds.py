import numpy as np
import pandas as pd

from panda_repro.folds import assign_folds, max_ratio_gap
from panda_repro.slides import connected_groups, popcounts, similarity_pairs


def test_similarity_threshold_090_is_hamming_6():
    h = np.array([0, 0b111111, 0b1111111], dtype=np.uint64)  # distances 6 and 7 from 0
    pairs, max_dist = similarity_pairs(h, 0.90)
    assert max_dist == 6
    assert {(i, j) for i, j, _ in pairs} == {(0, 1), (1, 2)}


def test_connected_groups_chain():
    g = connected_groups(5, [(0, 1, 2), (1, 2, 2), (3, 4, 4)])
    assert g[0] == g[1] == g[2] and g[3] == g[4] and g[0] != g[3]


def test_popcounts():
    assert popcounts(np.array([0, 1, 2**64 - 1], dtype=np.uint64)).tolist() == [0, 1, 64]


def test_groups_never_split_across_folds():
    rng = np.random.default_rng(0)
    n = 600
    feat = pd.DataFrame({"image_id": [f"s{i}" for i in range(n)],
                         "data_provider": rng.choice(["karolinska", "radboud"], n),
                         "isup_grade": rng.integers(0, 6, n)})
    groups = rng.integers(0, 200, n)
    folds = assign_folds(feat, groups)
    assert folds.groupby("group").fold.nunique().max() == 1
    assert set(folds.fold) == {0, 1, 2, 3, 4}
    assert max_ratio_gap(folds, "isup") < 10
