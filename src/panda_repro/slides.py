"""Slide-level features from low-resolution TIFF levels: perceptual hash and ink ratios."""

from __future__ import annotations

from pathlib import Path

import imagehash
import numpy as np
import tifffile
from PIL import Image

HASH_SIZE = 8  # 8x8 = 64-bit phash
HASH_BITS = HASH_SIZE * HASH_SIZE


def read_level(path: Path, level: int) -> np.ndarray:
    with tifffile.TiffFile(path) as tif:
        return tif.pages[level].asarray()


def phash_int(img: np.ndarray) -> int:
    """64-bit perceptual hash of an RGB image as a Python int."""
    h = imagehash.phash(Image.fromarray(img), hash_size=HASH_SIZE)
    return int("".join("1" if b else "0" for b in h.hash.flatten()), 2)


# ---- ink (pen mark) colour rules, applied to non-background pixels ----------------
# H&E tissue is pink/purple: R is high and roughly >= B, and G is the lowest channel.
# Marker ink breaks that pattern.
BG_MIN = 220      # all channels >= this -> background
BLUE_DIFF = 40    # blue ink:  B - R >= BLUE_DIFF and B - G >= BLUE_DIFF
GREEN_DIFF = 20   # green ink: G - R >= GREEN_DIFF (G never exceeds R in H&E)
BLACK_MAX = 50    # black ink: all channels <= BLACK_MAX


def ink_ratios(img: np.ndarray) -> dict:
    """Fractions of non-background pixels that look like blue / green / black ink."""
    x = img.astype(np.int16)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    fg = ~((r >= BG_MIN) & (g >= BG_MIN) & (b >= BG_MIN))
    n_fg = int(fg.sum())
    if n_fg == 0:
        return {"fg_frac": 0.0, "blue": 0.0, "green": 0.0, "black": 0.0}
    blue = fg & (b - r >= BLUE_DIFF) & (b - g >= BLUE_DIFF)
    green = fg & (g - r >= GREEN_DIFF)
    black = fg & (r <= BLACK_MAX) & (g <= BLACK_MAX) & (b <= BLACK_MAX)
    return {
        "fg_frac": n_fg / fg.size,
        "blue": blue.sum() / n_fg,
        "green": green.sum() / n_fg,
        "black": black.sum() / n_fg,
    }


# ---- grouping by hash similarity -------------------------------------------------
def hamming_matrix_row(hashes: np.ndarray, i: int) -> np.ndarray:
    return np.bitwise_count(hashes ^ hashes[i]).astype(np.int16)


def similarity_pairs(hashes: np.ndarray, min_sim: float):
    """All pairs (i < j) with 1 - hamming/64 >= min_sim."""
    max_dist = int(np.floor((1.0 - min_sim) * HASH_BITS + 1e-9))
    pairs = []
    for i in range(len(hashes) - 1):
        d = np.bitwise_count(hashes[i + 1:] ^ hashes[i])
        js = np.nonzero(d <= max_dist)[0]
        pairs.extend((i, i + 1 + j, int(d[j])) for j in js)
    return pairs, max_dist


def connected_groups(n: int, pairs) -> np.ndarray:
    """Union-find over pairs; returns group id per item (singletons get their own id)."""
    parent = np.arange(n)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, j, *_ in pairs:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)
    roots = np.array([find(i) for i in range(n)])
    _, gid = np.unique(roots, return_inverse=True)
    return gid


def slide_thumbnail(path: Path, max_side: int = 512, level: int = 2) -> np.ndarray:
    """Low-resolution slide image, downscaled so the long side is <= max_side."""
    import cv2

    img = read_level(path, level)
    s = max_side / max(img.shape[:2])
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return img


def hashes_from_hex(hex_list) -> np.ndarray:
    return np.array([int(x, 16) for x in hex_list], dtype=np.uint64)


def popcounts(hashes: np.ndarray) -> np.ndarray:
    """Number of 1 bits per hash (phash sets exactly 32 unless DCT values tie)."""
    return np.bitwise_count(hashes).astype(np.int16)


def pair_distance_hist(hashes: np.ndarray) -> np.ndarray:
    """Counts of hamming distance 0..HASH_BITS over all pairs i < j."""
    hist = np.zeros(HASH_BITS + 1, dtype=np.int64)
    for i in range(len(hashes) - 1):
        hist += np.bincount(np.bitwise_count(hashes[i + 1:] ^ hashes[i]),
                            minlength=HASH_BITS + 1)
    return hist


# ---- pen-mark suspects -------------------------------------------------------------
PEN_MIN = 0.05  # suspect if any ink ratio >= this fraction of foreground pixels


def pen_suspects(feat, thr: float = PEN_MIN):
    """Rows of slide_features whose blue/green/black ink ratio is >= thr (list only)."""
    cols = ["ink_blue", "ink_green", "ink_black"]
    m = feat[cols].max(axis=1)
    out = feat[m >= thr][["image_id", "data_provider", "isup_grade", "fg_frac"] + cols].copy()
    out["pen_color"] = out[cols].idxmax(axis=1).str.replace("ink_", "")
    out["ink_max"] = m[m >= thr]
    return out.sort_values("ink_max", ascending=False).reset_index(drop=True)
