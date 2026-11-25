"""Blending two models whose scores live on different scales (no torch needed).

The frozen recipe only looks at the *order* of the scores (top 1 %, spaced 300 m
apart, after suppression), so two models are blended by averaging their ranks:
each map becomes "what fraction of the valid area scores below this pixel", and
the blend is ``w * rank(U-Net) + (1 - w) * rank(LightGBM)``. A LightGBM
probability of 0.3 and a U-Net probability of 0.03 can mean the same thing;
their ranks can be compared directly.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

__all__ = ["rank01", "rank_blend"]


def rank01(pred: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Average ranks of ``pred`` over ``valid``, scaled to (0, 1]; NaN outside.

    Ties share the mean rank; NaN inside ``valid`` ranks lowest.
    """
    out = np.full(pred.shape, np.nan, dtype=np.float32)
    v = np.nan_to_num(np.asarray(pred, dtype=np.float64)[valid], nan=-np.inf)
    out[valid] = (rankdata(v, method="average") / v.size).astype(np.float32)
    return out


def rank_blend(a: np.ndarray, b: np.ndarray, valid: np.ndarray, w: float) -> np.ndarray:
    """``w * rank(a) + (1 - w) * rank(b)`` over ``valid``; NaN outside.

    ``w = 0`` keeps the order of ``b`` exactly, ``w = 1`` the order of ``a``.
    """
    if not 0.0 <= w <= 1.0:
        raise ValueError("w must be in [0, 1]")
    return np.where(valid, w * rank01(a, valid) + (1.0 - w) * rank01(b, valid), np.nan)
