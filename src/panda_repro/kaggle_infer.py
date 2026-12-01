"""Stand-alone inference for the Kaggle submission (needs only numpy, torch, timm, tifffile + imagecodecs).

Nothing from panda_repro is imported, so this one file can be attached to a notebook. Structure of the original
submitted_notebook.ipynb with our weights:
  Model 1 : per mode (sigmoid of fold 0 + mean sigmoid of folds 0-4) / 2, i.e. fold weights 0.6, 0.1, 0.1, 0.1, 0.1
            (cells 18-20; fold 0 is computed once here). C1 for submission (a), C0 for (b).
  Model 2 : mean of three final_2 folds (original numbers 1, 4, 5 -> our folds 0, 3, 4; cell 7).
  Both    : mode 0 + mode 2 average, 12 TTA views (mean of logits), value = sum of the first 5 sigmoids, fp32.
  Final   : 0.5 * Model 1 + 0.5 * Model 2, np.round (cells 23-24).
TIFF level 1 is read once per slide and gives the four mosaics (Model 1 / 2, mode 0 / 2).

Usage: python kaggle_infer.py --ids test.csv --images test_images --weights <dir> --m1 c1 --out raw.csv \
           [--device cuda:0] [--shard 0/2] ; then: python kaggle_infer.py --combine raw*.csv --m1 c1 --submission submission.csv
"""

import argparse
import csv
import os
import time

import numpy as np
import tifffile
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

M1_NAME, M2_NAME = "tf_efficientnet_b0.aa_in1k", "tf_efficientnet_b1.aa_in1k"
M1_FOLDS, M1_WEIGHTS = (0, 1, 2, 3, 4), (0.6, 0.1, 0.1, 0.1, 0.1)
F2_FOLDS = (0, 3, 4)
MODES = (0, 2)
P_W = 0.5


# ---------------------------------------------------------------- tiles
def read_level1(path) -> np.ndarray:
    with tifffile.TiffFile(path) as tif:
        return tif.pages[1].asarray()


def select_tiles(img, tile: int, n_tiles: int, mode: int) -> np.ndarray:
    h, w, _ = img.shape
    extra = (tile * mode) // 2
    pad_h = (tile - h % tile) % tile + extra
    pad_w = (tile - w % tile) % tile + extra
    padded = np.pad(img, ((pad_h // 2, pad_h - pad_h // 2), (pad_w // 2, pad_w - pad_w // 2), (0, 0)),
                    constant_values=255)
    gh, gw = padded.shape[0] // tile, padded.shape[1] // tile
    grid = padded.reshape(gh, tile, gw, tile, 3).swapaxes(1, 2).reshape(-1, tile, tile, 3)
    sums = grid.reshape(len(grid), -1).sum(axis=1, dtype=np.int64)
    tiles = grid[np.argsort(sums, kind="stable")[:n_tiles]]
    if len(tiles) < n_tiles:
        white = np.full((n_tiles - len(tiles), tile, tile, 3), 255, dtype=img.dtype)
        tiles = np.concatenate([tiles, white], axis=0)
    return tiles


def mosaic_m1(img, mode: int) -> np.ndarray:
    """Model 1: 256px x 36, row-major 6x6, RGB."""
    return select_tiles(img, 256, 36, mode).reshape(6, 6, 256, 256, 3).swapaxes(1, 2).reshape(1536, 1536, 3)


def mosaic_m2(img, mode: int) -> np.ndarray:
    """Model 2: 192px x 64, column-major 8x8, RGB."""
    return select_tiles(img, 192, 64, mode).reshape(8, 8, 192, 192, 3).transpose(1, 2, 0, 3, 4).reshape(1536, 1536, 3)


def slide_inputs(img) -> np.ndarray:
    """(4, 1536, 1536, 3) uint8, inverted: Model 1 mode 0 / 2 (BGR), Model 2 mode 0 / 2 (RGB)."""
    m1 = [mosaic_m1(img, m)[..., ::-1] for m in MODES]
    m2 = [mosaic_m2(img, m) for m in MODES]
    return 255 - np.stack(m1 + m2)


class SlideDataset(Dataset):
    def __init__(self, image_dir, ids):
        self.image_dir, self.ids = str(image_dir), list(ids)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, k):
        img = read_level1(os.path.join(self.image_dir, f"{self.ids[k]}.tiff"))
        return torch.from_numpy(slide_inputs(img))


# ---------------------------------------------------------------- models (same parameter names as in training)
class Model1Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model(M1_NAME, pretrained=False, num_classes=0)
        self.fc = nn.Linear(self.backbone.num_features, 5)

    def forward(self, x):
        return self.fc(self.backbone(x))


class GeM(nn.Module):
    def __init__(self, p: float = 3.0, eps: float = 1e-6):
        super().__init__()
        self.p, self.eps = nn.Parameter(torch.ones(1) * p), eps

    def forward(self, x):
        return F.avg_pool2d(x.clamp(min=self.eps).pow(self.p), (x.size(-2), x.size(-1))).pow(1.0 / self.p)


class SEBlock(nn.Module):
    def __init__(self, ch: int, r: int = 8):
        super().__init__()
        self.linear_1, self.linear_2 = nn.Linear(ch, ch // r), nn.Linear(ch // r, ch)

    def forward(self, x):
        return x * torch.sigmoid(self.linear_2(F.relu(self.linear_1(x), inplace=True)))


class Model2Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model(M2_NAME, pretrained=False, num_classes=0, global_pool="")
        ch = self.backbone.num_features
        self.pool = GeM()
        self.head = nn.Sequential(nn.Flatten(), SEBlock(ch), nn.Dropout(), nn.Linear(ch, 10))

    def forward(self, x):
        return self.head(self.pool(self.backbone.forward_features(x)))


def load_model(kind: str, path, device):
    model = (Model1Net() if kind == "m1" else Model2Net()).to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.eval()


def submission_models(weights_dir, m1: str) -> dict:
    """column name -> (kind, weight file) for submission (a) m1 = 'c1' or (b) m1 = 'c0'."""
    d = {f"{m1}_f{f}": ("m1", os.path.join(weights_dir, f"{m1}_fold{f}.pth")) for f in M1_FOLDS}
    return d | {f"f2_f{f}": ("m2", os.path.join(weights_dir, f"f2_fold{f}.pth")) for f in F2_FOLDS}


# ---------------------------------------------------------------- prediction
def tta_views(x):
    """HorizontalFlip x VerticalFlip x Rotate90(0, 90, 180): 12 views (NCHW)."""
    for h in (False, True):
        xh = x.flip(3) if h else x
        for v in (False, True):
            xv = xh.flip(2) if v else xh
            for k in (0, 1, 2):
                yield torch.rot90(xv, k, dims=(2, 3)) if k else xv


@torch.no_grad()
def predict_value(model, x) -> np.ndarray:
    acc = None
    for xa in tta_views(x):
        out = model(xa)
        acc = out if acc is None else acc + out
    return torch.sigmoid((acc / 12.0)[:, :5]).sum(1).cpu().numpy()


def to_float(u8, device):
    return u8.to(device, non_blocking=True).float().div_(255.0).permute(0, 3, 1, 2).contiguous()


def predict(ids, image_dir, models: dict, device="cuda", batch_m1: int = 4, batch_m2: int = 2, workers: int = 4,
            log=print) -> dict:
    """models: column -> (kind, weight file). Returns {"image_id": [...], "<column>_m<mode>": array, ...}."""
    device = torch.device(device)
    nets = {c: (kind, load_model(kind, p, device)) for c, (kind, p) in models.items()}
    out = {f"{c}_m{m}": [] for c in nets for m in MODES}
    dl = DataLoader(SlideDataset(image_dir, ids), batch_size=batch_m1, shuffle=False, num_workers=workers,
                    pin_memory=True)
    t0, done = time.perf_counter(), 0
    for batch in dl:
        for k, m in enumerate(MODES):
            xs = {"m1": [to_float(batch[:, k], device)],
                  "m2": [to_float(p, device) for p in batch[:, 2 + k].split(batch_m2)]}
            for c, (kind, net) in nets.items():
                out[f"{c}_m{m}"].append(np.concatenate([predict_value(net, x) for x in xs[kind]]))
        done += len(batch)
        if done % 40 < len(batch) or done == len(ids):
            el = time.perf_counter() - t0
            log(f"{done}/{len(ids)} slides, {el:.0f}s, {el / done:.2f} s/slide", flush=True)
    return {"image_id": list(ids)} | {c: np.concatenate(v) for c, v in out.items()}


# ---------------------------------------------------------------- combination
def slide_value(raw: dict, col: str) -> np.ndarray:
    return (np.asarray(raw[f"{col}_m0"], np.float64) + np.asarray(raw[f"{col}_m2"], np.float64)) / 2


def combine(raw: dict, m1: str) -> dict:
    v1 = sum(w * slide_value(raw, f"{m1}_f{f}") for f, w in zip(M1_FOLDS, M1_WEIGHTS))
    v2 = sum(slide_value(raw, f"f2_f{f}") for f in F2_FOLDS) / len(F2_FOLDS)
    v = P_W * v1 + (1 - P_W) * v2
    return {"image_id": list(raw["image_id"]), "model1": v1, "model2": v2, "value": v,
            "isup_grade": np.round(v).astype(int)}


def write_csv(path, d: dict, cols=None):
    if os.path.exists(path):
        raise SystemExit(f"refusing to overwrite {path}")
    cols = cols or list(d)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for i in range(len(d["image_id"])):
            w.writerow([d[c][i] if c == "image_id" else repr(float(d[c][i])) if c != "isup_grade" else int(d[c][i])
                        for c in cols])


def read_csv(paths) -> dict:
    out = None
    for p in paths:
        with open(p, newline="") as f:
            rows = list(csv.DictReader(f))
        if out is None:
            out = {c: [] for c in rows[0]}
        for r in rows:
            for c in out:
                out[c].append(r[c] if c == "image_id" else float(r[c]))
    return out


def read_ids(path) -> list:
    with open(path, newline="") as f:
        return [r["image_id"] for r in csv.DictReader(f)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m1", choices=["c0", "c1"], required=True)
    ap.add_argument("--ids"); ap.add_argument("--images"); ap.add_argument("--weights"); ap.add_argument("--out")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--shard", default="0/1", help="i/n: every n-th slide starting at i (one process per GPU)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--combine", nargs="+"); ap.add_argument("--submission")
    args = ap.parse_args()
    if args.combine:
        res = combine(read_csv(args.combine), args.m1)
        write_csv(args.submission, res, ["image_id", "isup_grade"])
        return
    if os.path.exists(args.out):
        raise SystemExit(f"refusing to overwrite {args.out}")
    i, n = (int(v) for v in args.shard.split("/"))
    ids = read_ids(args.ids)[i::n]
    write_csv(args.out, predict(ids, args.images, submission_models(args.weights, args.m1), args.device,
                                workers=args.workers))


if __name__ == "__main__":
    main()
