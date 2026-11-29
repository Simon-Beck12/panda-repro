"""final_2 pixel augmentation as in albumentations 0.4.1, applied on the GPU to float images.

Original order (src/configs/final_2.yaml 70-96): Transpose, HorizontalFlip, VerticalFlip, ShiftScaleRotate,
RandomBrightnessContrast, Cutout, all on the inverted float image (255 - x) / 255. Here the worker does the four
geometric transforms on uint8 and draws the parameters of the last two; the GPU applies them after / 255.

0.4.1 behaviour reproduced (read from the sdist, not executed):
  RandomBrightnessContrast (p 0.5): x * alpha + beta, then clip to [0, 1] (functional.py 1237-1250, @clipped 25-32);
    alpha = 1 + U(-0.2, 0.2), beta = U(-0.2, 0.2)                    (transforms.py 2308-2312)
  Cutout (p 0.5): 36 holes; centre y = randint(0, H), x = randint(0, W) (both ends included), 128 x 128 around
    the centre, clipped at the image border, fill 0                  (transforms.py 1468-1484)
"""

from __future__ import annotations

import random

import albumentations as A
import cv2
import torch

P = 0.5
LIMIT = 0.2
N_HOLES = 36
HOLE = 128
N_PARAMS = 4 + 4 * N_HOLES  # [rbc_on, alpha, beta, cutout_on, x1, y1, x2, y2, ...]


def geometric_transform() -> A.Compose:
    """The four geometric transforms of final_2 (ShiftScaleRotate: shift .0625, scale .1 defaults, rotate 10)."""
    return A.Compose([
        A.Transpose(p=P),
        A.HorizontalFlip(p=P),
        A.VerticalFlip(p=P),
        A.ShiftScaleRotate(rotate_limit=10, border_mode=cv2.BORDER_REFLECT_101, p=P),
    ])


def sample_params(rng: random.Random, height: int, width: int) -> list[float]:
    """Draw RandomBrightnessContrast and Cutout parameters in the 0.4.1 order (values drawn only if applied)."""
    out = [0.0, 1.0, 0.0, 0.0] + [0.0] * (4 * N_HOLES)
    if rng.random() < P:
        out[0] = 1.0
        out[1] = 1.0 + rng.uniform(-LIMIT, LIMIT)
        out[2] = rng.uniform(-LIMIT, LIMIT)
    if rng.random() < P:
        out[3] = 1.0
        clip = lambda v, hi: min(max(v, 0), hi)
        for n in range(N_HOLES):
            y = rng.randint(0, height)
            x = rng.randint(0, width)
            out[4 + 4 * n:8 + 4 * n] = [clip(x - HOLE // 2, width), clip(y - HOLE // 2, height),
                                        clip(x + HOLE // 2, width), clip(y + HOLE // 2, height)]
    return out


def apply_params(x: torch.Tensor, params: torch.Tensor) -> torch.Tensor:
    """x: float NHWC in [0, 1] (modified in place), params: (N, N_PARAMS) on the CPU."""
    for img, p in zip(x, params.tolist()):
        if p[0]:
            img.mul_(p[1]).add_(p[2]).clamp_(0.0, 1.0)
        if p[3]:
            for n in range(N_HOLES):
                x1, y1, x2, y2 = (int(v) for v in p[4 + 4 * n:8 + 4 * n])
                img[y1:y2, x1:x2] = 0.0
    return x
