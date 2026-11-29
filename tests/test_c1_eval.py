import pandas as pd

from panda_repro.c1_eval import qwk_abc


def test_qwk_abc_sets():
    ids = [f"s{i}" for i in range(8)]
    base = pd.DataFrame({"image_id": ids, "provider": ["karolinska", "radboud"] * 4,
                         "isup": [0, 1, 2, 3, 4, 5, 0, 1]})
    c1 = base.assign(pred=[0, 1, 2, 3, 4, 5, 5, 0])   # last two badly wrong
    c0 = base.assign(pred=[0, 1, 2, 3, 4, 4, 0, 1])
    t = qwk_abc(c1, c0, {"s6", "s7"}).set_index("평가")
    assert t.loc["(a) C1, 남은 슬라이드", "n"] == 6 and t.loc["(b) C1, 전체 10,615장", "n"] == 8
    assert t.loc["(a) C1, 남은 슬라이드", "전체"] == 1.0
    assert t.loc["(b) C1, 전체 10,615장", "전체"] < 1.0
