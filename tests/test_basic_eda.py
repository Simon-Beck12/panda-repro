from pathlib import Path

import pandas as pd
import pytest

from panda_repro import basic_eda as be

ROOT = Path(__file__).resolve().parents[1]


def _toy():
    return pd.DataFrame({"image_id": list("abcdef"),
                         "data_provider": ["karolinska"] * 3 + ["radboud"] * 3,
                         "isup_grade": [0, 2, 3, 0, 4, 5],
                         "gleason_score": ["0+0", "4+3", "4+3", "negative", "3+5", "5+4"]})


def test_gleason_rule_flags_only_off_rule_rows():
    s = _toy()
    s["isup_rule"] = s.gleason_score.map(be.GLEASON_TO_ISUP)
    bad = be.label_rule_check(s)
    assert list(bad.image_id) == ["b"] and bad["규칙상 ISUP"].iloc[0] == 3


def test_value_counts_table_percent_sums_to_100():
    t = be.value_counts_table(_toy(), "isup_grade", be.ISUP)
    assert t["전체 장"].sum() == 6 and abs(t["radboud %"].sum() - 100) < 0.2
    assert list(t.index) == [0, 2, 3, 4, 5]


@pytest.mark.skipif(not (ROOT / "outputs" / "mask_eda" / "mask_stats.csv").exists() or
                    not (ROOT / "data" / "train_images").exists(), reason="needs data lists and TIFFs")
def test_load_real_tables():
    d = be.load(ROOT)
    s = d["slides"]
    assert len(s) == 10616 and s.image_id.is_unique
    assert s.data_provider.value_counts().to_dict() == {"karolinska": 5456, "radboud": 5160}
    assert len(be.label_rule_check(s)) == 1
    assert int((~s.has_mask.astype(bool)).sum()) == 100
    assert set(be.spearman_with_isup(s).columns) == {"전체", "karolinska", "radboud"}
    assert "-0." not in be.conclusion_md(d)
