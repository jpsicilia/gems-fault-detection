"""Global input normalisation for the U-Net (v7), stored as int8.

A CNN needs its inputs on comparable scales. The bands of GEMS are very
different (magnetics, radiometrics, slopes, curvatures) and many have heavy
tails, so a plain z-score would let a few extreme pixels squash the rest.

``gauss_rank_fit`` / ``gauss_rank_apply`` map every channel through its own
empirical distribution onto a standard normal ("Gauss rank"): the median goes
to 0, the 84th percentile to +1, the 99.9th to about +3.1. The map is monotone
(order is kept) and fitted **once on the whole valid area**, never per tile:
Hermant (2025) found that a per-tile z-score exaggerates the relief of flat
areas.

The result is stored as int8 (``to_int8``): z * 36, so the step is 1/36 of a
standard deviation and the range ±3.5 fits in ±127. Missing values become 0
(the median); a separate mask channel tells the model where data is missing.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtri

__all__ = ["INT8_SCALE", "gauss_rank_fit", "gauss_rank_apply", "to_int8", "from_int8"]

INT8_SCALE = 36.0


def gauss_rank_fit(
    values: np.ndarray, *, n_knots: int = 1024, max_samples: int = 2_000_000, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Knots ``(q, z)`` of the map: ``q`` are quantiles of the finite values,
    ``z`` the matching standard-normal quantiles.

    Repeated quantiles (a flat stretch of the distribution, e.g. many zeros) are
    merged into one knot whose ``z`` is the mean of theirs, so ``q`` is strictly
    increasing. At most ``max_samples`` values (random, seeded) are used.
    """
    v = np.asarray(values, dtype=np.float64).ravel()
    v = v[np.isfinite(v)]
    if v.size == 0:
        raise ValueError("no finite values")
    if v.size > max_samples:
        v = np.random.default_rng(seed).choice(v, size=max_samples, replace=False)
    p = (np.arange(n_knots) + 0.5) / n_knots
    q = np.quantile(v, p)
    z = ndtri(p)
    uq, inv = np.unique(q, return_inverse=True)
    uz = np.bincount(inv, weights=z) / np.bincount(inv)
    return uq, uz


def gauss_rank_apply(x: np.ndarray, knots: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Apply the fitted map (float32). Beyond the end knots the value is held at
    the end ``z`` (about ±3.3); NaN becomes 0."""
    q, z = knots
    x = np.asarray(x, dtype=np.float64)
    if q.size == 1:  # a constant channel carries no information
        out = np.zeros(x.shape, dtype=np.float32)
    else:
        out = np.interp(x, q, z).astype(np.float32)
    out[~np.isfinite(x)] = 0.0
    return out


def to_int8(z: np.ndarray, scale: float = INT8_SCALE) -> np.ndarray:
    """Round ``z * scale`` to int8, clipped to ±127."""
    return np.clip(np.rint(np.asarray(z, dtype=np.float32) * scale), -127, 127).astype(np.int8)


def from_int8(a: np.ndarray, scale: float = INT8_SCALE) -> np.ndarray:
    """Back to float32 (the U-Net does this on the GPU, per batch)."""
    return np.asarray(a, dtype=np.float32) / scale
