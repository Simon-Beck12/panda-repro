"""Per-tile ink (pen mark) measurement on saved 6x6 mosaics."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from panda_repro.slides import ink_ratios

TILE = 256
GRID = 6
TILE_INK_MIN = 0.10   # a tile is an "ink tile" if any ink ratio >= this ...
TILE_FG_MIN = 0.02    # ... and at least this fraction of its pixels is non-background


def load_mosaic(png: Path) -> np.ndarray:
    return cv2.cvtColor(cv2.imread(str(png)), cv2.COLOR_BGR2RGB)


def split_tiles(m: np.ndarray, tile: int = TILE) -> np.ndarray:
    g = m.shape[0] // tile
    return m.reshape(g, tile, g, tile, 3).swapaxes(1, 2).reshape(g * g, tile, tile, 3)


def tile_ink(m: np.ndarray, tile: int = TILE) -> dict:
    """Per-tile arrays (row-major order = selection order): fg_frac, blue, green, black, ink."""
    rs = [ink_ratios(t) for t in split_tiles(m, tile)]
    out = {k: np.array([r[k] for r in rs]) for k in ["fg_frac", "blue", "green", "black"]}
    out["ink_max"] = np.maximum.reduce([out["blue"], out["green"], out["black"]])
    out["ink"] = (out["ink_max"] >= TILE_INK_MIN) & (out["fg_frac"] >= TILE_FG_MIN)
    return out


def slide_ink_summary(image_id: str, tiles_dir: Path) -> dict:
    t = tile_ink(load_mosaic(tiles_dir / f"{image_id}.png"))
    idx = np.nonzero(t["ink"])[0]
    return {"image_id": image_id,
            "n_tissue": int((t["fg_frac"] >= TILE_FG_MIN).sum()),
            "n_ink": int(t["ink"].sum()),
            "n_ink_first12": int(t["ink"][:12].sum()),
            "first_ink_rank": int(idx[0]) if len(idx) else -1,
            "ink_ranks": " ".join(map(str, idx)),
            "tile_ink_max": " ".join(f"{v:.3f}" for v in t["ink_max"])}
