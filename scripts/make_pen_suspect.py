"""Write data/pen_suspect.csv: slides whose blue/green/black ink ratio >= PEN_MIN.

List only; nothing is excluded from training. Never overwrites.
Usage: uv run python scripts/make_pen_suspect.py
"""

from pathlib import Path

import pandas as pd

from panda_repro.slides import PEN_MIN, pen_suspects

ROOT = Path(__file__).resolve().parents[1]


def main():
    out = ROOT / "data" / "pen_suspect.csv"
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    feat = pd.read_csv(ROOT / "data" / "slide_features.csv", keep_default_na=False)
    pen = pen_suspects(feat)
    pen.to_csv(out, index=False)
    print(f"thr={PEN_MIN} wrote {out} ({len(pen)} rows)")
    print(pen.groupby(["data_provider", "pen_color"]).size().to_string())


if __name__ == "__main__":
    main()
