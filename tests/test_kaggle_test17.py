from panda_repro.kaggle_test17 import time_table


def test_time_projection_separates_fixed_and_per_slide():
    r = {"timing": {"n": 17, "c1": {"seconds": 260.0, "stdout": "17/17 slides, 230s, 10.00 s/slide\n"},
                    "c0": {"seconds": 170.0, "stdout": "17/17 slides, 170s, 10.00 s/slide\n"}}}
    t = time_table(r).set_index("submission")
    a = t.loc["(a) C1 + final_2"]
    assert a.fixed_s == 90 and abs(a.h_1000 - (90 + 10000) / 3600) < 1e-9 and a.slides_in_limit == 2151
    assert t.loc["(b) C0 + final_2"].fixed_s == 0
