"""Linearity features: does the band look like a line here, and in which direction?

For a band and a length scale L (metres), four features per pixel:

- ``coh``  : coherence of the structure tensor, ((l1 - l2) / (l1 + l2))^2 in [0, 1].
             1 = the gradients all point the same way (a straight edge or line);
             0 = no preferred direction (flat or blob-like).
- ``sin2``, ``cos2``: orientation of the dominant gradient as sin(2θ), cos(2θ).
             Doubling the angle makes 1° and 179° (almost the same line) close,
             and removes the 180° ambiguity of a direction.
- ``hes``  : signed eigenvalue ratio of the Hessian,
             sign(h1) * (|h1| - |h2|) / (|h1| + |h2|) with |h1| >= |h2|, in [-1, 1].
             Near ±1 = a ridge or valley (curved across, straight along);
             near 0 = a bowl, a dome or flat ground.
             Positive = valley (curves up), negative = ridge (curves down).

Scales: derivatives at sigma_d = L / 2, structure tensor integrated over
rho = L (both in pixels after dividing by the pixel size).

NaN (outside the area) is filled with the nearest valid value before filtering,
so the edge of the area does not create a fake strong edge; NaN is restored
afterwards.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

__all__ = ["nearest_fill", "linearity_features", "LINEARITY_SUFFIXES"]

LINEARITY_SUFFIXES = ("coh", "sin2", "cos2", "hes")
_EPS = 1e-12


def nearest_fill(a: np.ndarray) -> np.ndarray:
    """Replace NaN with the value of the nearest valid pixel (float64 copy)."""
    a = np.asarray(a, dtype=np.float64)
    nan = ~np.isfinite(a)
    if not nan.any():
        return a.copy()
    idx = ndimage.distance_transform_edt(nan, return_distances=False, return_indices=True)
    return a[tuple(idx)]


def linearity_features(
    a: np.ndarray, scale_m: float, *, pixel_size_m: float = 100.0
) -> dict[str, np.ndarray]:
    """The four linearity features of band ``a`` at length scale ``scale_m``."""
    nan = ~np.isfinite(np.asarray(a, dtype=np.float64))
    f = nearest_fill(a)
    sd = max(scale_m / pixel_size_m / 2.0, 0.5)
    rho = max(scale_m / pixel_size_m, 1.0)

    # structure tensor
    gy = ndimage.gaussian_filter(f, sd, order=(1, 0))
    gx = ndimage.gaussian_filter(f, sd, order=(0, 1))
    jxx = ndimage.gaussian_filter(gx * gx, rho)
    jyy = ndimage.gaussian_filter(gy * gy, rho)
    jxy = ndimage.gaussian_filter(gx * gy, rho)
    diff = jxx - jyy
    root = np.sqrt(diff * diff + 4.0 * jxy * jxy)  # = l1 - l2
    trace = jxx + jyy  # = l1 + l2
    coh = (root / (trace + _EPS)) ** 2
    cos2 = diff / (root + _EPS)
    sin2 = 2.0 * jxy / (root + _EPS)

    # Hessian
    hxx = ndimage.gaussian_filter(f, sd, order=(0, 2))
    hyy = ndimage.gaussian_filter(f, sd, order=(2, 0))
    hxy = ndimage.gaussian_filter(f, sd, order=(1, 1))
    half_tr = 0.5 * (hxx + hyy)
    rad = np.sqrt(0.25 * (hxx - hyy) ** 2 + hxy * hxy)
    l_a, l_b = half_tr + rad, half_tr - rad
    big = np.where(np.abs(l_a) >= np.abs(l_b), l_a, l_b)
    small = np.where(np.abs(l_a) >= np.abs(l_b), l_b, l_a)
    hes = np.sign(big) * (np.abs(big) - np.abs(small)) / (np.abs(big) + np.abs(small) + _EPS)

    out = {"coh": coh, "sin2": sin2, "cos2": cos2, "hes": hes}
    for k, v in out.items():
        v = v.astype(np.float32)
        v[nan] = np.nan
        out[k] = v
    return out
