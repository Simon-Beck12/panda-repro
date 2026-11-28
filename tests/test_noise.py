import pandas as pd

from panda_repro.noise import removal_table, removed_final2, removed_model1


def make():
    # gaps: a .2, b .9, c 1.4, d 1.05, e 1.7, f 1.55
    return pd.DataFrame({"image_id": list("abcdef"), "fold": 0, "gleason_score": "3+3",
                         "provider": ["radboud", "radboud", "karolinska", "karolinska", "radboud", "karolinska"],
                         "isup": [0, 2, 0, 2, 5, 5], "probs_raw": [0.2, 2.9, 1.4, 3.05, 3.3, 3.45]})


def test_model1_threshold_16():
    assert set(removed_model1(make()).image_id) == {"e"}  # only gap 1.7 > 1.6


def test_final2_provider_grade_thresholds():
    # a rad g0 .2<=1.3 keep | b rad g2 .9>.8 remove | c ka g0 1.4<=1.5 keep
    # d ka g2 1.05>1.0 remove | e rad g5 1.7>1.3 remove | f ka g5 1.55>1.5 remove
    assert set(removed_final2(make()).image_id) == {"b", "d", "e", "f"}


def test_removal_table_counts():
    d = make()
    t = removal_table(d, removed_final2(d), "x").set_index("group")
    assert t.loc["전체", "removed"] == 4 and t.loc["radboud", "removed"] == 2 and t.loc["ISUP 5", "removed"] == 2
