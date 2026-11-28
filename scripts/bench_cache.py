"""Parallel (process pool) load-speed benchmark of an existing cache dir vs the PNGs.

Output: <cache>/bench_parallel.csv (refuses to overwrite)
Usage:  uv run python scripts/bench_cache.py --cache data/cache_test --workers 8
"""

import argparse
from pathlib import Path

import pandas as pd

from panda_repro.cache import bench_parallel

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--workers", type=int, nargs="+", default=[8])
    ap.add_argument("--modes", type=int, nargs="+", default=[0])
    args = ap.parse_args()
    cache = ROOT / args.cache
    out = cache / "bench_parallel.csv"
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    index = pd.read_csv(cache / "index.csv")
    res = []
    for m in args.modes:
        for w in args.workers:
            for state in ("cold", "warm"):
                res += bench_parallel(index, ROOT / "data" / "tiles", cache, m, w, state)
    b = pd.DataFrame(res)
    b.to_csv(out, index=False)
    print(b.groupby(["mode", "workers", "state", "source"]).img_per_s.median().unstack().to_string())


if __name__ == "__main__":
    main()
