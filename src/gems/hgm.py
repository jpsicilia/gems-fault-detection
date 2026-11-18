"""Ridges of the horizontal gradient magnitude (HGM): edges of buried bodies (v5b).

A near-vertical contact, such as a fault juxtaposing rocks of different
density or magnetisation, produces a potential-field anomaly whose horizontal
gradient is largest right above the contact. Blakely and Simpson (1986) locate
these edges as the maxima (ridge lines) of the HGM. Faults buried under basin
fill have no scarp for the lidar to see, but they can still show up here.

For a band ``a`` and a length scale L (metres), with sigma = L / 2 in pixels:

- ``hgm``    : |gradient| of the Gaussian-smoothed field (units of ``a`` per metre).
- ``ridge``  : ridge strength of the HGM, max(0, -smallest Hessian eigenvalue of
               the HGM), i.e. how sharply it peaks across the edge.
- ``rcount`` : in how many of 4 directions (E-W, N-S, two diagonals) the HGM is
               larger than both neighbours at distance max(1, round(sigma / 2))
               pixels (Blakely and Simpson's test), 0..4.
- ``dridge`` : distance (m) to the nearest ridge pixel inside the valid area
               (rcount >= 2 and HGM above its median over the valid area).

NaN (outside the area) is filled with the nearest valid value before filtering,
as in v4's linearity features; ridges outside the valid area are discarded so
the fill cannot create ridges that valid pixels measure distances to.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from gems.linearity import nearest_fill

__all__ = ["HGM_SUFFIXES", "hgm_features"]

HGM_SUFFIXES = ("hgm", "ridge", "rcount", "dridge")


def _shift(a: np.ndarray, dr: int, dc: int) -> np.ndarray:
    """a shifted by (dr, dc) with edge values repeated (out[r, c] = a[r + dr, c + dc])."""
    p = max(abs(dr), abs(dc))
    padded = np.pad(a, p, mode="edge")
    h, w = a.shape
    return padded[p + dr : p + dr + h, p + dc : p + dc + w]


def hgm_features(
    a: np.ndarray,
    scale_m: float,
    *,
    pixel_size_m: float = 100.0,
    valid: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """The four HGM-ridge features of band ``a`` at length scale ``scale_m``."""
    a = np.asarray(a, dtype=np.float64)
    nan = ~np.isfinite(a)
    valid = ~nan if valid is None else (np.asarray(valid, dtype=bool) & ~nan)
    f = nearest_fill(a)
    sigma = max(scale_m / pixel_size_m / 2.0, 0.5)

    gx = ndimage.gaussian_filter(f, sigma, order=(0, 1)) / pixel_size_m
    gy = ndimage.gaussian_filter(f, sigma, order=(1, 0)) / pixel_size_m
    hgm = np.hypot(gx, gy)

    # ridge strength: curvature of the HGM across its ridge
    s = max(sigma / 2.0, 0.5)
    hxx = ndimage.gaussian_filter(hgm, s, order=(0, 2))
    hyy = ndimage.gaussian_filter(hgm, s, order=(2, 0))
    hxy = ndimage.gaussian_filter(hgm, s, order=(1, 1))
    lam_min = 0.5 * (hxx + hyy) - np.sqrt(0.25 * (hxx - hyy) ** 2 + hxy**2)
    ridge = np.maximum(0.0, -lam_min)

    # Blakely-Simpson count of directions with a local maximum
    d = max(1, int(round(sigma / 2.0)))
    thr = np.median(hgm[valid]) if valid.any() else np.inf
    eps = 1e-6 * thr if np.isfinite(thr) and thr > 0 else 0.0  # float noise is not a maximum
    rcount = np.zeros(a.shape, dtype=np.int8)
    for dr, dc in ((0, d), (d, 0), (d, d), (d, -d)):
        rcount += (hgm > _shift(hgm, dr, dc) + eps) & (hgm > _shift(hgm, -dr, -dc) + eps)

    ridges = (rcount >= 2) & (hgm >= thr) & valid
    if ridges.any():
        dridge = ndimage.distance_transform_edt(~ridges, sampling=pixel_size_m)
    else:
        dridge = np.full(a.shape, np.inf)

    out = {"hgm": hgm, "ridge": ridge, "rcount": rcount.astype(np.float64), "dridge": dridge}
    for k, v in out.items():
        v = v.astype(np.float32)
        v[nan] = np.nan
        out[k] = v
    return out
