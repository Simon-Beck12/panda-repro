"""Debug 5 (notebook 26): real training items of fold 0 through the full final_2 path with tile dropout.

For each item and seed, F2Dataset (final_2), DropF2Dataset random (A) and cancer_free (B) get the same seed, so mode,
geometric transform and brightness / contrast + Cutout are the same and only the dropout differs (tests/test_m2drop.py).
Checks: (a) erased pixels before the geometric transform are exactly 0 and number k x 192 x 192 x 3; (b) the share of
tissue pixels (inverted mean > 15 / 255) left in the final image, per item, for final_2 / A / B; Cutout on or off.
Outputs (refuse to overwrite): outputs/model2_drop/debug/pipeline_items.csv (N items), pipeline_examples.npz (6 items,
final images downscaled to 384)
Usage: uv run python scripts/drop_debug_pipeline.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from panda_repro import drop_debug as dg
from panda_repro.dataset_m2 import F2Dataset, load_rows, split_fold
from panda_repro.dataset_m2drop import DropF2Dataset, TILE

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "model2_drop" / "debug"
N, N_EX, SEED = 300, 6, 1000


def main():
    files = [OUT / "pipeline_items.csv", OUT / "pipeline_examples.npz"]
    for p in files:
        if p.exists():
            raise SystemExit(f"refusing to overwrite {p}")
    cache = ROOT / "data" / "cache"
    rows = load_rows(cache, ROOT / "data" / "train.csv")
    remove = set(pd.read_csv(ROOT / "outputs/model2/noise_removed_final2_rad13_08_ka15_10.csv").image_id)
    tr, _ = split_fold(rows[~rows.image_id.isin(remove)].reset_index(drop=True), 0)
    ks = np.random.default_rng(SEED).choice(len(tr), N, replace=False)
    ds = {"F2": F2Dataset(cache, tr), "A": DropF2Dataset(cache, tr, "random"), "B": DropF2Dataset(cache, tr, "cancer_free")}
    recs, ex = [], {k: [] for k in ("F2", "A", "B")}
    ex_meta = []
    for i, (k, items) in enumerate(dg.pipeline_items(ds, ks, SEED)):
        rec = {"k": int(k), "image_id": tr.image_id[k], "provider": tr.provider[k], "isup": int(tr.isup[k])}
        for name in ("A", "B"):
            pre, tiles, mode = dg.pre_transform(ds[name], int(k), SEED)
            assert np.array_equal(tiles, items[name][1]) and mode == items[name][2]
            zero = int((pre == 0).all(axis=-1).sum())
            rec[f"n_drop_{name}"] = len(tiles)
            rec[f"erased_px_ok_{name}"] = bool(all((pre[(t % 8) * TILE:(t % 8 + 1) * TILE, (t // 8) * TILE:(t // 8 + 1) * TILE] == 0).all()
                                                   for t in tiles))
            rec[f"zero_px_pre_{name}"] = zero
        for name, (xf, _, mode, p) in items.items():
            rec[f"tissue_{name}"] = dg.visible_tissue(xf)
            rec["cutout_on"] = bool(p[3])
            rec["mode"] = mode if mode is not None else rec.get("mode")
        recs.append(rec)
        if i < N_EX:
            for name, (xf, *_ ) in items.items():
                ex[name].append((xf.numpy()[::4, ::4] * 255).round().astype(np.uint8))
            ex_meta.append((tr.image_id[k], tr.provider[k], int(tr.isup[k]), rec["n_drop_A"], rec["n_drop_B"], rec["cutout_on"]))
        if i % 50 == 0:
            print(i, flush=True)
    t = pd.DataFrame(recs)
    t.to_csv(files[0], index=False)
    np.savez_compressed(files[1], F2=np.stack(ex["F2"]), A=np.stack(ex["A"]), B=np.stack(ex["B"]),
                        meta=np.array(ex_meta, dtype=object))
    print("erased pixels exactly 0:", t.erased_px_ok_A.all(), t.erased_px_ok_B.all())
    print(t.groupby("cutout_on")[["tissue_F2", "tissue_A", "tissue_B", "n_drop_A", "n_drop_B"]].mean().round(4))
    print(t[["tissue_F2", "tissue_A", "tissue_B"]].mean().round(4))


if __name__ == "__main__":
    main()
