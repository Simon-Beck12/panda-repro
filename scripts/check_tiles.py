"""Verify tile mosaics and save a preview grid.

Usage: uv run python scripts/check_tiles.py --dir data/tiles_test --grid-n 20
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--modes", type=int, nargs="+", default=[0, 2])
    ap.add_argument("--size", type=int, default=1536)
    ap.add_argument("--n-tiles", type=int, default=36)
    ap.add_argument("--grid-n", type=int, default=20)
    ap.add_argument("--grid-cols", type=int, default=5)
    ap.add_argument("--cell", type=int, default=384)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    d = Path(args.dir)
    man = pd.read_csv(d / "manifest.csv")

    bad = []
    for image_id in man.image_id:
        for mode in args.modes:
            p = d / f"mode{mode}" / f"{image_id}.png"
            img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            if img is None:
                bad.append((image_id, mode, "missing/unreadable"))
            elif img.shape != (args.size, args.size, 3) or img.dtype != np.uint8:
                bad.append((image_id, mode, f"shape={img.shape} dtype={img.dtype}"))
    n_png = sum(len(list((d / f"mode{m}").glob("*.png"))) for m in args.modes)
    print(f"slides={len(man)} png_files={n_png} bad={len(bad)}")
    for b in bad:
        print("BAD", *b)

    for mode in args.modes:
        short = man[man[f"n_info_mode{mode}"] < args.n_tiles]
        print(f"\nmode{mode} short slides ({len(short)}):")
        if len(short):
            print(short[["image_id", "data_provider", "isup_grade", "level_h", "level_w",
                         f"n_info_mode{mode}"]].to_string(index=False))

    # preview grid: grid_n slides (mode 0), spread over provider/grade, labelled
    pick = man.sample(n=min(args.grid_n, len(man)), random_state=args.seed)
    pick = pick.sort_values(["data_provider", "isup_grade"]).reset_index(drop=True)
    cols = args.grid_cols
    rows = -(-len(pick) // cols)
    c = args.cell
    grid = np.full((rows * c, cols * c, 3), 255, np.uint8)
    for i, r in pick.iterrows():
        img = cv2.imread(str(d / "mode0" / f"{r.image_id}.png"))
        img = cv2.resize(img, (c, c), interpolation=cv2.INTER_AREA)
        label = f"{r.data_provider[:3]} isup{r.isup_grade} {r.image_id[:8]}"
        cv2.rectangle(img, (0, 0), (c, 22), (0, 0, 0), -1)
        cv2.putText(img, label, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        y, x = divmod(i, cols)
        grid[y * c:(y + 1) * c, x * c:(x + 1) * c] = img
    out = d / f"grid_{len(pick)}_mode0.png"
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    cv2.imwrite(str(out), grid)
    print(f"\ngrid: {out}")
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
