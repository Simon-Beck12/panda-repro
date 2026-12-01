import ast
from pathlib import Path

import numpy as np
import pytest
import torch

from panda_repro import kaggle_infer as k
from panda_repro import tiles_m2
from panda_repro.train_lib import Model1Net
from panda_repro.train_m2_lib import Model2Net, tta_views


def _img(h=700, w=900, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


def test_file_is_standalone():
    src = Path(k.__file__).read_text()
    mods = {n.split(".")[0] for node in ast.walk(ast.parse(src)) if isinstance(node, (ast.Import, ast.ImportFrom))
            for n in ([a.name for a in node.names] if isinstance(node, ast.Import) else [node.module])}
    assert mods <= {"argparse", "csv", "os", "time", "numpy", "tifffile", "timm", "torch"}


@pytest.mark.parametrize("shape", [(700, 900), (2300, 2500), (1536, 1024)])
def test_tiles_match_training_code(shape):
    img = _img(*shape)
    mt = tiles_m2.make_tiles_module()
    for mode in (0, 2):
        assert (k.mosaic_m1(img, mode) == mt.mosaic(mt.select_tiles(img, 256, 36, mode)[0])).all()
        assert (k.mosaic_m2(img, mode) == tiles_m2.build_mosaic(img, mode)[0]).all()
    x = k.slide_inputs(img)
    assert x.shape == (4, 1536, 1536, 3) and (x[0] == 255 - k.mosaic_m1(img, 0)[..., ::-1]).all()
    assert (x[3] == 255 - k.mosaic_m2(img, 2)).all()


def test_tta_views_and_parameter_names():
    x = torch.rand(1, 3, 8, 8)
    assert all((a == b).all() for a, b in zip(k.tta_views(x), tta_views(x), strict=True))
    for mine, theirs in ((k.Model1Net(), Model1Net(pretrained=False)), (k.Model2Net(), Model2Net(pretrained=False))):
        a, b = mine.state_dict(), theirs.state_dict()
        assert list(a) == list(b) and all(a[n].shape == b[n].shape for n in a)


def test_combine_matches_original_formula(tmp_path):
    rng = np.random.default_rng(0)
    n = 7
    raw = {"image_id": [f"s{i}" for i in range(n)]}
    for c in [f"c1_f{f}" for f in range(5)] + [f"f2_f{f}" for f in (0, 3, 4)]:
        for m in (0, 2):
            raw[f"{c}_m{m}"] = rng.uniform(0, 5, n)
    r = k.combine(raw, "c1")
    m1 = 0
    for m in (0, 2):  # cells 19-20: (fold 0 + mean of 5 folds), both modes, / 4
        m1 = m1 + raw[f"c1_f0_m{m}"] + sum(raw[f"c1_f{f}_m{m}"] for f in range(5)) / 5
    m1 = m1 / 4
    m2 = sum((raw[f"f2_f{f}_m0"] + raw[f"f2_f{f}_m2"]) / 2 for f in (0, 3, 4)) / 3
    assert np.allclose(r["model1"], m1) and np.allclose(r["model2"], m2)
    assert (r["isup_grade"] == np.round(0.5 * m1 + 0.5 * m2)).all()
    k.write_csv(tmp_path / "raw.csv", raw)
    back = k.read_csv([tmp_path / "raw.csv"])
    assert all(np.array_equal(back[c], raw[c]) for c in raw)
    with pytest.raises(SystemExit):
        k.write_csv(tmp_path / "raw.csv", raw)
