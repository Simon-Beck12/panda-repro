"""Debug 2 (notebook 26): final_2, A, B (fold 0-3 weights) on their validation slides with tiles erased at test time.

Mode 0, no TTA, fp32, batch 2 (as oof_m2.py, but a single view). Conditions (drop_debug.CONDITIONS): none, random8,
random16 (tissue tiles), cancer_free16 (tissue tiles without cancer; random without a mask), cancer_only16 (cancer
tiles; nothing erased without a mask). k is fixed, min(k, candidates). The same tiles for every model
(Generator SeedSequence([7, cache row, condition number])). All non-excluded slides of the fold, like the OOF.
Output (refuses to overwrite): outputs/model2_drop/debug/robust_raw.csv
  image_id, fold, provider, isup, model, cond, n_erased, value (sum of sigmoid of the first 5 logits)
Usage: uv run python scripts/drop_debug_robust.py
"""

import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from panda_repro import drop_debug as dg
from panda_repro.dataset_m2 import load_rows, prepare_batch, split_fold
from panda_repro.train_m2_lib import Model2Net

ROOT = Path(__file__).resolve().parents[1]
RUNS = {"F2": "outputs/model2_final2/final2_fold{f}_seed1222_ep30",
        "A": "outputs/model2_drop/drop_random_fold{f}_seed1222_ep30",
        "B": "outputs/model2_drop/drop_cancer_free_fold{f}_seed1222_ep30"}


@torch.no_grad()
def main():
    out = ROOT / "outputs" / "model2_drop" / "debug" / "robust_raw.csv"
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda")
    cache = ROOT / "data" / "cache"
    rows = load_rows(cache, ROOT / "data" / "train.csv")
    parts = []
    for f in (0, 1, 2, 3):
        _, va = split_fold(rows, f)
        for m, fmt in RUNS.items():
            model = Model2Net(pretrained=False).to(device)
            model.load_state_dict(torch.load(ROOT / fmt.format(f=f) / "model_latest.pth", map_location=device))
            model.eval()
            for cond in dg.CONDITIONS:
                t0 = time.perf_counter()
                dl = DataLoader(dg.ErasedValDataset(cache, va, cond), batch_size=2, num_workers=4, pin_memory=True)
                vals, ne = [], []
                for x, y, n in dl:
                    x, _ = prepare_batch((x, y), device)
                    vals.append(torch.sigmoid(model(x)[:, :5]).sum(1).cpu())
                    ne.append(n)
                d = va[["image_id", "fold", "provider", "isup"]].assign(
                    model=m, cond=cond, n_erased=torch.cat(ne).numpy(), value=torch.cat(vals).numpy())
                parts.append(d)
                print(f"fold {f} {m} {cond}: {time.perf_counter() - t0:.0f}s", flush=True)
    pd.concat(parts, ignore_index=True).to_csv(out, index=False)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
