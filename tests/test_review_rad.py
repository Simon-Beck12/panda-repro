import numpy as np
import pandas as pd
import cv2

from panda_repro import review_rad as rr


def test_mask_isup_rules():
    assert rr.mask_isup({3: 0, 4: 0, 5: 0}) == (0, "none")
    assert rr.mask_isup({3: 100, 4: 0, 5: 0}) == (1, "3+3")
    assert rr.mask_isup({3: 60, 4: 40, 5: 0}) == (2, "3+4")
    assert rr.mask_isup({3: 40, 4: 60, 5: 0}) == (3, "4+3")
    assert rr.mask_isup({3: 97, 4: 3, 5: 0}) == (1, "3+3")      # 4 below 5% of the pattern area
    assert rr.mask_isup({3: 0, 4: 100, 5: 0}) == (4, "4+4")
    assert rr.mask_isup({3: 0, 4: 30, 5: 70}) == (5, "5+4")
    assert rr.mask_isup({3: 70, 4: 0, 5: 30}) == (4, "3+5")


def test_blur_score_lower_for_blurred_tissue():
    rng = np.random.default_rng(0)
    sharp = np.full((1536, 1536, 3), 255, np.uint8)
    sharp[:192 * 2] = rng.integers(0, 200, (192 * 2, 1536, 3), dtype=np.uint8)
    soft = cv2.GaussianBlur(sharp, (0, 0), 3)
    (b1, n1), (b2, n2) = rr.blur_score(sharp), rr.blur_score(soft)
    assert n1 == 16 and b2 < b1 / 10
    assert np.isnan(rr.blur_score(np.full((1536, 1536, 3), 255, np.uint8))[0])


def _groups():
    rows = []
    for d, i in rr.CELLS:
        n = 3 if (d, i) == ("under", 2) else 9
        err = -2 if d == "under" else 2
        rows += [{"image_id": f"{d}{i}_{k}", "isup": i, "pred": i + err, "err": err, "group": "error", "direction": d} for k in range(n)]
    rows += [{"image_id": f"c{i}_{k}", "isup": i, "pred": i, "err": 0, "group": "control", "direction": ""} for i in range(6) for k in range(10)]
    return pd.DataFrame(rows)


def test_sample_small_cell_fully_included_and_blind_order():
    g = _groups()
    s1, s2 = rr.draw_sample(g), rr.draw_sample(g)
    assert s1.equals(s2)
    assert len(s1) == 3 + 7 * 6 + 24 and s1.review_id.tolist()[:2] == ["R01", "R02"]
    assert (s1.image_id.str.startswith("under2")).sum() == 3
    assert not (s1.group.iloc[:24] == "error").all()        # mixed, not errors first
    cc = rr.cell_counts(g)
    assert cc.n_sample.tolist() == [3] + [6] * 7


def test_label_columns_blank_without_mask():
    m = pd.DataFrame({"mask": [True, False, True], "mask_isup": [3, np.nan, 1], "isup": [5, 4, 1], "pred": [3, 2, 3]})
    m = rr.label_columns(m)
    assert m.d_mask_label.tolist()[0] == 2 and np.isnan(m.d_mask_label[1]) and m.mask_closer_to_pred[1] is None
    assert m.mask_closer_to_pred[0] is True or m.mask_closer_to_pred[0] == True
    assert m.mask_closer_to_pred[2] == False


def test_boot_diff_interval_contains_shift():
    rng = np.random.default_rng(1)
    r = rr.boot_diff(rng.normal(1, 1, 400), rng.normal(0, 1, 3000), np.median, n=500)
    assert r["ci_lo"] < r["diff"] < r["ci_hi"] and r["ci_lo"] > 0.7 and r["ci_hi"] < 1.3
    assert rr.boot_diff([1, 2, np.nan], [1, 2], np.mean, n=10)["n_error"] == 2
