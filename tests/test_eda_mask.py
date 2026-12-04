import numpy as np
import pandas as pd

from panda_repro import eda_mask as em


def _mask(values: dict, shape=(10, 10)) -> np.ndarray:
    """(H, W, 3) mask whose channel 0 holds value -> pixel count, the rest 0."""
    flat = np.zeros(shape[0] * shape[1], np.uint8)
    i = 0
    for v, n in values.items():
        flat[i:i + n] = v
        i += n
    m = np.zeros(shape + (3,), np.uint8)
    m[..., 0] = flat.reshape(shape)
    return m


def test_radboud_values_and_cancer_frac():
    s = em.pixel_stats(_mask({1: 20, 2: 20, 3: 30, 4: 20, 5: 10}), "radboud")
    assert [s[f"px_{k}"] for k in range(6)] == [0, 20, 20, 30, 20, 10] and s["px_other"] == 0
    assert s["tissue_px"] == 100
    assert np.isclose(s["cancer_frac"], 0.6)                      # (3 + 4 + 5) / tissue
    assert (s["mask_isup"], s["mask_gleason"]) == (2, "3+4")      # review_rad.mask_isup
    assert s["ch1_nonzero"] == 0 and s["ch2_nonzero"] == 0


def test_karolinska_values_and_cancer_frac():
    s = em.pixel_stats(_mask({1: 75, 2: 25}), "karolinska")
    assert s["tissue_px"] == 100
    assert np.isclose(s["cancer_frac"], 0.25)                     # 2 / tissue
    assert np.isnan(s["mask_isup"]) and s["mask_gleason"] is None  # no ISUP for karolinska
    # the same array read as radboud: 2 is benign epithelium, no cancer
    r = em.pixel_stats(_mask({1: 75, 2: 25}), "radboud")
    assert r["cancer_frac"] == 0 and (r["mask_isup"], r["mask_gleason"]) == (0, "none")


def test_out_of_rule_values_channels_and_empty_mask():
    m = _mask({1: 10, 3: 5, 7: 2})
    m[0, 0, 1] = 9
    s = em.pixel_stats(m, "karolinska")
    assert s["px_other"] == 2 and s["tissue_px"] == 17 and s["ch1_nonzero"] == 1
    df = pd.DataFrame([{**s, "provider": "karolinska"}, {**em.pixel_stats(_mask({1: 10, 3: 5, 7: 2}), "radboud"), "provider": "radboud"}])
    assert list(em.out_of_rule_px(df)) == [7, 2]                 # karolinska >= 3, radboud >= 6
    e = em.pixel_stats(_mask({}), "radboud")
    assert e["tissue_px"] == 0 and np.isnan(e["cancer_frac"])


def test_missing_mask_row(tmp_path):
    import tifffile
    (tmp_path / "data/train_images").mkdir(parents=True)
    (tmp_path / "data/train_label_masks").mkdir(parents=True)
    img = np.full((64, 64, 3), 255, np.uint8)
    with tifffile.TiffWriter(tmp_path / "data/train_images/a.tiff") as w:
        for k in (1, 4, 16):
            w.write(img[::k, ::k])
    r = em.slide_stats(tmp_path, "a", "radboud", 3, "4+3")
    assert r["has_mask"] is False and r["img_shape_l2"] == "4x4x3"
    assert all(r[c] is None for c in ("mask_level_read", "px_0", "tissue_px", "cancer_frac", "mask_isup"))
    assert list(r) == em.COLUMNS
    with tifffile.TiffWriter(tmp_path / "data/train_label_masks/a_mask.tiff") as w:
        for k in (1, 4, 16):
            w.write(_mask({4: 4096}, (64, 64))[::k, ::k])
    r = em.slide_stats(tmp_path, "a", "radboud", 3, "4+3")
    assert r["has_mask"] and r["mask_level_read"] == 2 and r["shape_match"] and r["px_4"] == 16 and r["mask_isup"] == 4


def test_negative_gleason():
    assert em.is_negative("negative") and em.is_negative("0+0") and em.is_negative("none")
    assert not em.is_negative("3+3")
