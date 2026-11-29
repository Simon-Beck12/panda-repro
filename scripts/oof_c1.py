"""C1 predictions for all 10,615 slides (kept + removed) and the a/b/c QWK table.

For fold f, the C1 epoch-20 model predicts every non-excluded slide of fold f, including the slides removed by
the noise list (needed for (b)). Same validation pipeline as train.py: mode 0 cache, no augmentation, no TTA, fp32,
batch 3. The kept slides must match train.py's own oof.csv (checked and printed).

Outputs (refuse to overwrite), outputs/model1_c1/: oof_all_10615.csv, qwk_abc.csv, qwk_per_fold.csv
Usage: uv run python scripts/oof_c1.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from panda_repro.c1_eval import qwk_abc
from panda_repro.dataset import MosaicDataset, collate_mix, load_remove_ids, prepare_batch, split_fold
from panda_repro.metrics import qwk
from panda_repro.train_lib import Model1Net, preds_from_logits

ROOT = Path(__file__).resolve().parents[1]
C1 = ROOT / "outputs" / "model1_c1"
REMOVE = ROOT / "outputs" / "model2" / "noise_removed_model1_thresh16.csv"


@torch.no_grad()
def predict(model, rows, device):
    dl = DataLoader(MosaicDataset(ROOT / "data" / "cache", rows), batch_size=3, shuffle=False, num_workers=8,
                    pin_memory=True, collate_fn=collate_mix)
    out = []
    for b in dl:
        x, _ = prepare_batch(b, device)
        out.append(model(x).float().cpu().numpy())
    return np.concatenate(out)


def main():
    outs = [C1 / f for f in ("oof_all_10615.csv", "qwk_abc.csv", "qwk_per_fold.csv")]
    for p in outs:
        if p.exists():
            raise SystemExit(f"refusing to overwrite {p}")
    device = torch.device("cuda")
    removed = load_remove_ids(REMOVE)
    parts, per_fold = [], []
    for f in range(5):
        _, va_all = split_fold(ROOT / "data" / "cache", f)  # no drop: all slides of the fold
        model = Model1Net(pretrained=False).to(device)
        model.load_state_dict(torch.load(C1 / f"fold{f}_seed42_ep20" / "model_epoch20.pth", map_location=device))
        model.eval()
        logits = predict(model, va_all, device)
        raw, pred = preds_from_logits(logits)
        d = va_all[["image_id", "fold", "provider", "isup"]].assign(pred_raw=raw, pred=pred,
                                                                    removed=va_all.image_id.isin(removed))
        own = pd.read_csv(C1 / f"fold{f}_seed42_ep20" / "oof.csv")[["image_id", "pred_raw"]]
        chk = d.merge(own, on="image_id", suffixes=("", "_train"))
        diff = float(np.abs(chk.pred_raw - chk.pred_raw_train).max())
        per_fold.append({"fold": f, "n_all": len(d), "n_removed": int(d.removed.sum()),
                         "qwk_kept": qwk(d[~d.removed].isup, d[~d.removed].pred, 6), "qwk_all": qwk(d.isup, d.pred, 6),
                         "max_abs_diff_vs_train_oof": diff})
        print(per_fold[-1], flush=True)
        parts.append(d)
    c1_all = pd.concat(parts, ignore_index=True)
    assert c1_all.image_id.is_unique and len(c1_all) == 10615
    c1_all.to_csv(outs[0], index=False)
    c0 = pd.read_csv(ROOT / "outputs" / "model1" / "oof_5fold.csv")
    tab = qwk_abc(c1_all, c0, removed)
    tab.to_csv(outs[1], index=False)
    pd.DataFrame(per_fold).to_csv(outs[2], index=False)
    print(tab.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
