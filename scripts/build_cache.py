"""Convert mosaic PNGs (data/tiles/mode{0,2}) into uint8 memmap caches.

Row order follows data/folds.csv. All slides are kept, including data/exclude.csv
(flagged in index.csv `excluded`), so the row of a slide never depends on the exclusion list;
training code drops excluded rows.

Usage:
  uv run python scripts/build_cache.py --sample 100 --out data/cache_test --bench   # test
  uv run python scripts/build_cache.py --out data/cache                             # all slides
Refuses to overwrite an existing cache directory's files.
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from panda_repro.cache import SHAPE1, bench, build_cache, make_index, verify_cache

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sample", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--modes", type=int, nargs="+", default=[0, 2])
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--bench", action="store_true", help="verify pixels and time PNG vs memmap")
    args = ap.parse_args()

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    for f in ["index.csv", "meta.json", "verify.csv", "bench.csv"]:
        if (out / f).exists():
            raise SystemExit(f"refusing to overwrite {out / f}")

    folds = pd.read_csv(ROOT / "data" / "folds.csv")
    ex = set(pd.read_csv(ROOT / "data" / "exclude.csv").image_id)
    index = make_index(folds, ex, args.sample, args.seed)
    tiles_root = ROOT / "data" / "tiles"

    t0 = time.perf_counter()
    timings = build_cache(index, tiles_root, out, args.modes, args.workers)
    index.to_csv(out / "index.csv", index=False)
    meta = {"shape": [len(index), *SHAPE1], "dtype": "uint8", "channels": "RGB",
            "format": "npy (np.load(path, mmap_mode='r'))", "row_order": "data/folds.csv order",
            "source": "data/tiles/mode{m}/{image_id}.png", "sample": args.sample, "seed": args.seed,
            "excluded_rows": int(index.excluded.sum()), "build": {str(k): v for k, v in timings.items()},
            "wall_s": round(time.perf_counter() - t0, 1)}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print(json.dumps(meta, indent=1, ensure_ascii=False))

    if args.bench:
        v = verify_cache(index, tiles_root, out, args.modes)
        v.to_csv(out / "verify.csv", index=False)
        print(f"verify: rows={len(v)} total_diff_values={int(v.n_diff.sum())} max_abs={int(v.max_abs_diff.max())}")
        res = []
        for m in args.modes:
            for state in ("cold", "warm"):
                res += bench(index, tiles_root, out, m, state)
        b = pd.DataFrame(res)
        b.to_csv(out / "bench.csv", index=False)
        print(b.groupby(["mode", "state", "source"]).img_per_s.median().unstack().to_string())


if __name__ == "__main__":
    main()
