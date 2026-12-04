import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from panda_repro import dataset_m2seg as ds
from panda_repro.train_m2seg_lib import Model2SegNet, seg_loss


def test_seg_loss_matches_cross_entropy_with_ignore():
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(3, 3, 6, 6, generator=g)
    target = torch.randint(0, 3, (3, 6, 6), generator=g).to(torch.uint8)
    target[0] = ds.IGNORE                       # a slide without a mask
    target[1, :2] = ds.IGNORE                   # some ignored cells
    loss, n = seg_loss(logits, target)
    ref = F.cross_entropy(logits, target.long(), ignore_index=ds.IGNORE)
    assert n == int((target != ds.IGNORE).sum()) and torch.allclose(loss, ref)
    zero, n0 = seg_loss(logits, torch.full_like(target, ds.IGNORE))
    assert n0 == 0 and float(zero) == 0.0


def test_model_heads_per_center_and_classification_unchanged():
    torch.manual_seed(0)
    m = Model2SegNet(pretrained=False).eval()
    x = torch.rand(2, 3, 256, 256)
    with torch.no_grad():
        logits = m(x)
        l2, s = m(x, torch.tensor([0, 1]))
        f = m.backbone.forward_features(x)
    assert logits.shape == (2, 10) and torch.equal(logits, l2)
    assert s.shape == (2, 3, 8, 8)              # stride 32 -> 1536 gives 48 x 48
    assert torch.allclose(s[0], m.seg[0](f)[0]) and torch.allclose(s[1], m.seg[1](f)[1])


def test_cutout_cells_and_tissue_ignore():
    p = [0.0, 1.0, 0.0, 1.0] + [0.0] * 144
    p[4:8] = [0, 0, 64, 64]                     # covers cells (0..1, 0..1) fully
    p[8:12] = [100, 100, 110, 140]              # less than half of any cell
    c = ds.cutout_cells(p)
    assert c.sum() == 4 and c[:2, :2].all()
    p[3] = 0.0
    assert not ds.cutout_cells(p).any()          # Cutout not applied
    t = np.zeros((48, 48), np.uint8)
    t[0, 1] = 2
    img = np.zeros((1536, 1536, 3), np.uint8)    # inverted: 0 = white background
    img[:32, :64] = 200                          # tissue in cells (0, 0) and (0, 1)
    out = ds.ignore_tissue_without_mask(t, img)
    assert out[0, 0] == ds.IGNORE and out[0, 1] == 2 and out[1, 1] == 0


def _dataset(seed_masks=0):
    """2 fake slides: tissue (dark) exactly where the target is 1 / 2; slide 1 has no mask."""
    rng = np.random.default_rng(seed_masks)
    t = rng.integers(0, 3, (6, 6)).repeat(8, 0).repeat(8, 1).astype(np.uint8)   # 48 x 48 blocks
    raw = np.full((1536, 1536, 3), 255, np.uint8)
    raw[ds.enlarge(t) > 0] = 60
    cache = np.stack([raw, raw])
    m48 = np.stack([t, np.full((48, 48), ds.IGNORE, np.uint8)])
    rows = pd.DataFrame({"row": [0, 1], "isup": [3, 0], "gleason1": [4, 0], "provider": ["radboud", "karolinska"]})
    d = ds.SegF2Dataset("unused", rows, mode_aug=True)
    d._mm, d._m48 = {0: cache, 2: cache}, {0: m48, 2: m48}
    return d, t


def test_dataset_aligned_seeded_and_no_mask():
    d, t = _dataset()
    agree, counted = 0, 0
    for s in range(8):
        np.random.seed(s)
        d.seed(s)
        x, y, params, target, center = d[0]
        tissue = ds.cell_mean(x.numpy()) > 255 - ds.TISSUE_MEAN
        keep = target != ds.IGNORE
        agree += int(((target.numpy() > 0) == tissue)[keep.numpy()].sum())
        counted += int(keep.sum())
        np.random.seed(s)
        d.seed(s)
        x2, _, p2, t2, _ = d[0]
        assert torch.equal(x, x2) and torch.equal(target, t2) and torch.equal(params, p2)
        assert center.item() == 0 and y[:3].sum() == 3
        assert (target[torch.from_numpy(ds.cutout_cells(params.tolist()))] == ds.IGNORE).all()
    assert counted > 0 and agree / counted > 0.97      # image and target moved together (edges blur a little)
    np.random.seed(0)
    d.seed(0)
    _, _, _, target, center = d[1]
    assert (target == ds.IGNORE).all() and center.item() == 1
