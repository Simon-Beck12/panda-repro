"""Compare N random cache rows with their PNGs, and check index.csv row counts.

Output: <cache>/verify_<n>.csv (refuses to overwrite)
Usage:  uv run python scripts/verify_cache.py --cache data/cache --n 200 --seed 0
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from panda_repro.cache import open_cache, verify_cache

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", type=int, default=0)
    args = ap.parse_args()
    cache = ROOT / args.cache
    out = cache / f"verify_{args.n}.csv"
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")

    index = pd.read_csv(cache / "index.csv")
    folds = pd.read_csv(ROOT / "data" / "folds.csv")
    mm = open_cache(cache, args.mode)
    checks = {"index_rows": len(index), "memmap_rows": int(mm.shape[0]),
              "excluded_rows": int(index.excluded.sum()),
              "excluded_ids": index.image_id[index.excluded].tolist(),
              "rows_are_0_to_n-1": bool((index.row.values == range(len(index))).all()),
              "image_id_order_equals_folds": bool((index.image_id.values == folds.image_id.values).all())}
    v = verify_cache(index.sample(args.n, random_state=args.seed), ROOT / "data" / "tiles", cache, (args.mode,))
    v.to_csv(out, index=False)
    checks |= {"compared": len(v), "total_diff_values": int(v.n_diff.sum()), "max_abs_diff": int(v.max_abs_diff.max())}
    (cache / f"verify_{args.n}.json").write_text(json.dumps(checks, indent=1))
    print(json.dumps(checks, indent=1))


if __name__ == "__main__":
    main()
