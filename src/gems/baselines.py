"""Very simple models to test the practice exam before using LightGBM.

They are deliberately dumb: if the circuit (folds -> training -> whole-map
prediction -> scoring) works, they give small but sensible scores, and their
ranking tells us something about the practice exam itself.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

__all__ = ["gradient_magnitude", "binned_rate_model", "distance_prior_model"]


def gradient_magnitude(arr: np.ndarray, *, pixel_size_m: float = 100.0) -> np.ndarray:
    """Size of the local change of ``arr`` (per metre). NaN stays NaN.

    NaN is filled with the median before differencing so that the edges of the
    area do not produce huge fake gradients.
    """
    a = np.asarray(arr, dtype=np.float64)
    nan = ~np.isfinite(a)
    filled = np.where(nan, np.nanmedian(a), a)
    gy, gx = np.gradient(filled, pixel_size_m)
    out = np.hypot(gx, gy)
    out[nan] = np.nan
    return out.astype(np.float32)


def binned_rate_model(feature: np.ndarray, valid: np.ndarray, *, n_bins: int = 20):
    """One-feature model: cut the feature into quantile bins and predict, for
    each bin, the share of training pixels that are visible faults, scaled so
    that the best bin is 1.

    Returns ``model(target, k)`` for ``run_practice``.
    """
    ok = valid & np.isfinite(feature)
    edges = np.unique(np.quantile(feature[ok], np.linspace(0, 1, n_bins + 1)))
    bins = np.full(feature.shape, -1, dtype=np.int32)
    bins[ok] = np.clip(np.searchsorted(edges, feature[ok], side="right") - 1, 0, None)
    n = len(edges)

    def model(target: np.ndarray, k: int) -> np.ndarray:
        b = bins[ok]
        pos = np.bincount(b, weights=target[ok].astype(np.float64), minlength=n)
        tot = np.bincount(b, minlength=n)
        rate = np.divide(pos, tot, out=np.zeros(n), where=tot > 0)
        rate = rate / rate.max() if rate.max() > 0 else rate
        pred = np.zeros(feature.shape, dtype=np.float32)
        pred[ok] = rate[b]
        return pred

    return model


def distance_prior_model(*, scale_m: float = 1000.0, pixel_size_m: float = 100.0):
    """No features at all: probability decays with the distance to the nearest
    visible fault, ``exp(-d / scale_m)``.

    It is a legitimate model in the real exam (known faults are given), and it
    is the one most sensitive to the block size: the farther the hidden faults
    sit from the visible ones, the worse it does.
    """

    def model(target: np.ndarray, k: int) -> np.ndarray:
        d = ndimage.distance_transform_edt(target == 0, sampling=pixel_size_m)
        return np.exp(-d / scale_m).astype(np.float32)

    return model
