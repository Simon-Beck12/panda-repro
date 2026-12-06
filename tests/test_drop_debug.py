import numpy as np

from panda_repro import dataset_m2drop as dd
from panda_repro import drop_debug as dg


def test_isup_from_patterns_biopsy_rule():
    assert dg.isup_from_patterns(np.array([0, 0, 0])) == 0
    assert dg.isup_from_patterns(np.array([10, 0, 0])) == 1          # 3+3
    assert dg.isup_from_patterns(np.array([10, 3, 0])) == 2          # 3+4
    assert dg.isup_from_patterns(np.array([3, 10, 0])) == 3          # 4+3
    assert dg.isup_from_patterns(np.array([0, 10, 0])) == 4          # 4+4
    assert dg.isup_from_patterns(np.array([10, 0, 1])) == 4          # 3+5
    assert dg.isup_from_patterns(np.array([10, 5, 1])) == 4          # 3 primary, highest other 5 -> 3+5
    assert dg.isup_from_patterns(np.array([0, 10, 2])) == 5          # 4+5
    assert dg.isup_from_patterns(np.array([0, 0, 4])) == 5           # 5+5


def test_label_sim_cancer_free_never_changes_cancer_and_random_can():
    tissue = np.zeros(64, np.uint8); tissue[:20] = 1
    cancer = np.zeros(64, np.uint8); cancer[:2] = 1                  # 2 cancer tiles among 20 tissue tiles
    px = np.zeros((64, 3), int); px[0, 0] = 50; px[1, 2] = 5          # pattern 3 in tile 0, pattern 5 in tile 1
    b = dg.label_sim("cancer_free", cancer, tissue, px, 300, np.random.default_rng(0))
    assert b["all_cancer_erased"] == 0 and b["pattern_vanished"] == 0 and b["mask_isup_changed"] == 0
    assert b["cancer_share_after"] > b["cancer_share_before"] == 0.1
    a = dg.label_sim("random", cancer, tissue, px, 2000, np.random.default_rng(0))
    assert a["all_cancer_erased"] > 0 and a["max_pattern_vanished"] > 0 and a["mask_isup_down"] > 0
    assert abs(a["cancer_share_after"] - 0.1) < 0.01                 # random keeps the share on average


def test_test_tiles_conditions():
    tissue = np.zeros(64, np.uint8); tissue[:40] = 1
    cancer = np.zeros(64, np.uint8); cancer[:10] = 1
    rng = np.random.default_rng(0)
    assert len(dg.test_tiles("none", cancer, tissue, rng)) == 0
    assert len(dg.test_tiles("random16", cancer, tissue, rng)) == 16
    t = dg.test_tiles("cancer_only16", cancer, tissue, rng)
    assert len(t) == 10 and (cancer[t] == 1).all()                   # fewer candidates than k
    t = dg.test_tiles("cancer_free16", cancer, tissue, rng)
    assert (cancer[t] == 0).all() and (tissue[t] == 1).all()
    no_mask = np.full(64, dd.NO_MASK, np.uint8)
    assert len(dg.test_tiles("cancer_only16", no_mask, tissue, rng)) == 0
