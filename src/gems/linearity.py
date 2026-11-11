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

Two ways to handle NaN (outside the area); NaN is restored afterwards in both:

- ``mask_aware=False`` (v4): fill NaN with the nearest valid value, then filter.
  No fake strong edge at the border, but the fill copies the edge values
  outwards in straight stripes, which wide filters can read as lines.
- ``mask_aware=True`` (v4b): normalized convolution. Every Gaussian average uses
  only valid pixels, G(a·m) / G(m), and the derivatives are the exact
  derivatives of that ratio (quotient rule). The structure tensor is averaged
  over valid pixels only. Nothing is invented outside the area (the raster
  border counts as outside too). Near the edge the window is one-sided, which
  still biases the orientation a little (on edge-cut noise, about a third of
  the nearest-fill bias).

``min_coverage`` (both modes): set the features to NaN where less than this
share of the effective window, a Gaussian of sqrt(sigma_d^2 + rho^2), falls
inside the area: "don't know" instead of a biased value. LightGBM routes NaN.

With ``intensity=True`` two more features say how strong the line is (the four
above are ratios and carry no strength):

- ``tr``   : trace of the structure tensor, l1 + l2 (mean squared gradient).
- ``lmax`` : |largest Hessian eigenvalue| (how sharp the ridge or valley is).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

__all__ = [
    "INTENSITY_SUFFIXES",
    "LINEARITY_SUFFIXES",
    "linearity_features",
    "masked_derivatives",
    "nearest_fill",
]

LINEARITY_SUFFIXES = ("coh", "sin2", "cos2", "hes")
INTENSITY_SUFFIXES = ("tr", "lmax")
_EPS = 1e-12


def nearest_fill(a: np.ndarray) -> np.ndarray:
    """Replace NaN with the value of the nearest valid pixel (float64 copy)."""
    a = np.asarray(a, dtype=np.float64)
    nan = ~np.isfinite(a)
    if not nan.any():
        return a.copy()
    idx = ndimage.distance_transform_edt(nan, return_distances=False, return_indices=True)
    return a[tuple(idx)]


def masked_derivatives(a: np.ndarray, m: np.ndarray, sigma: float) -> tuple[np.ndarray, ...]:
    """Gaussian derivatives of the normalized convolution S = G(a·m) / G(m).

    Returns (sx, sy, sxx, syy, sxy), the exact derivatives of S, from
    N = S·D with N = G(a·m), D = G(m) (product rule solved for S's derivatives).
    ``a`` may hold NaN where ``m`` is 0. Axis 0 is y, axis 1 is x.
    """
    m = np.asarray(m, dtype=np.float64)
    a0 = np.where(m > 0, np.nan_to_num(np.asarray(a, dtype=np.float64)), 0.0) * m

    def g(x, order):
        return ndimage.gaussian_filter(x, sigma, order=order, mode="constant")

    d = np.maximum(g(m, (0, 0)), 1e-9)
    s = g(a0, (0, 0)) / d
    dx, dy = g(m, (0, 1)), g(m, (1, 0))
    sx = (g(a0, (0, 1)) - s * dx) / d
    sy = (g(a0, (1, 0)) - s * dy) / d
    sxx = (g(a0, (0, 2)) - 2.0 * sx * dx - s * g(m, (0, 2))) / d
    syy = (g(a0, (2, 0)) - 2.0 * sy * dy - s * g(m, (2, 0))) / d
    sxy = (g(a0, (1, 1)) - sx * dy - sy * dx - s * g(m, (1, 1))) / d
    return sx, sy, sxx, syy, sxy


def linearity_features(
    a: np.ndarray,
    scale_m: float,
    *,
    pixel_size_m: float = 100.0,
    mask_aware: bool = False,
    intensity: bool = False,
    min_coverage: float | None = None,
) -> dict[str, np.ndarray]:
    """Linearity features of band ``a`` at length scale ``scale_m``.

    Keys: ``LINEARITY_SUFFIXES`` (+ ``INTENSITY_SUFFIXES`` if ``intensity``).
    """
    nan = ~np.isfinite(np.asarray(a, dtype=np.float64))
    sd = max(scale_m / pixel_size_m / 2.0, 0.5)
    rho = max(scale_m / pixel_size_m, 1.0)

    if mask_aware:
        m = (~nan).astype(np.float64)
        gx, gy, hxx, hyy, hxy = masked_derivatives(a, m, sd)
        dm = np.maximum(ndimage.gaussian_filter(m, rho, mode="constant"), 1e-9)

        def integrate(x):  # average over valid pixels only
            return ndimage.gaussian_filter(x * m, rho, mode="constant") / dm

    else:
        f = nearest_fill(a)
        gy = ndimage.gaussian_filter(f, sd, order=(1, 0))
        gx = ndimage.gaussian_filter(f, sd, order=(0, 1))
        hxx = ndimage.gaussian_filter(f, sd, order=(0, 2))
        hyy = ndimage.gaussian_filter(f, sd, order=(2, 0))
        hxy = ndimage.gaussian_filter(f, sd, order=(1, 1))

        def integrate(x):
            return ndimage.gaussian_filter(x, rho)

    # structure tensor
    jxx = integrate(gx * gx)
    jyy = integrate(gy * gy)
    jxy = integrate(gx * gy)
    diff = jxx - jyy
    root = np.sqrt(diff * diff + 4.0 * jxy * jxy)  # = l1 - l2
    trace = jxx + jyy  # = l1 + l2
    coh = (root / (trace + _EPS)) ** 2
    cos2 = diff / (root + _EPS)
    sin2 = 2.0 * jxy / (root + _EPS)

    # Hessian
    half_tr = 0.5 * (hxx + hyy)
    rad = np.sqrt(0.25 * (hxx - hyy) ** 2 + hxy * hxy)
    l_a, l_b = half_tr + rad, half_tr - rad
    big = np.where(np.abs(l_a) >= np.abs(l_b), l_a, l_b)
    small = np.where(np.abs(l_a) >= np.abs(l_b), l_b, l_a)
    hes = np.sign(big) * (np.abs(big) - np.abs(small)) / (np.abs(big) + np.abs(small) + _EPS)

    out = {"coh": coh, "sin2": sin2, "cos2": cos2, "hes": hes}
    if intensity:
        out["tr"] = trace
        out["lmax"] = np.abs(big)
    unknown = nan
    if min_coverage is not None:
        cover = ndimage.gaussian_filter(
            (~nan).astype(np.float64), float(np.hypot(sd, rho)), mode="constant"
        )
        unknown = nan | (cover < min_coverage)
    for k, v in out.items():
        v = v.astype(np.float32)
        v[unknown] = np.nan
        out[k] = v
    return out
