"""Terrain features from a 10 m DEM, summarised to the 100 m grid (v5a).

For a length scale L (metres) and a DEM with pixel size p:

- derivatives with Gaussian-derivative kernels at sigma_d = L / 2 (in pixels: L / 2p);
- ``slope{L}`` : degrees, atan(|gradient| / p);
- ``coh{L}``   : coherence of the structure tensor integrated over rho = L,
                 ((l1 - l2) / (l1 + l2))^2 in [0, 1] (as in ``gems.linearity``);
- ``curv{L}``  : |largest Hessian eigenvalue| / p^2 (1/m): how sharp a ridge or valley is.

All three are invariant to flipping or swapping the axes, so they do not depend
on the sign conventions of the tool that computes them (Earth Engine or scipy).
The kernels are built here (``gauss_kernels``) and passed as fixed weights to
Earth Engine, so both computations use the same numbers.

``block_summaries`` reduces a 10 m map to the 100 m grid: max, p90 and standard
deviation of the f x f subpixels of each cell (f = 10). ``load_exports`` places
exported 100 m GeoTIFF pieces on the reference grid.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import ndimage

__all__ = [
    "TERRAIN_KINDS",
    "SUMMARIES",
    "gauss_kernels",
    "separable",
    "terrain_features",
    "block_summaries",
    "terrain_band_names",
    "load_exports",
]

TERRAIN_KINDS = ("slope", "coh", "curv")
SUMMARIES = ("max", "p90", "stdDev")  # Earth Engine's suffixes
_EPS = 1e-12


def gauss_kernels(sigma_px: float, truncate: float = 4.0):
    """1-D Gaussian, first- and second-derivative kernels, exact on polynomials.

    Sampled and truncated, the derivative kernels are slightly off: the second
    derivative does not sum to 0, so a flat plane at 1500 m would get a false
    curvature proportional to its elevation. They are corrected so that
    sum(g) = 1, d/dx of x is 1, and d2/dx2 of a constant is 0 and of x^2 is 2.
    """
    r = int(truncate * float(sigma_px) + 0.5)
    x = np.arange(-r, r + 1, dtype=np.float64)
    g = np.exp(-0.5 * x**2 / sigma_px**2)
    g /= g.sum()
    dg = -x / sigma_px**2 * g
    dg /= -np.sum(x * dg)  # convolution with x gives -sum(x k): make it 1
    d2g = (x**2 / sigma_px**4 - 1.0 / sigma_px**2) * g
    d2g -= d2g.mean()  # constant -> 0
    d2g *= 2.0 / np.sum(x**2 * d2g)  # x^2 -> 2
    return g, dg, d2g


def separable(a: np.ndarray, kx: np.ndarray, ky: np.ndarray) -> np.ndarray:
    """Convolve with kx along x (axis 1) then ky along y (axis 0)."""
    out = ndimage.convolve1d(np.asarray(a, dtype=np.float64), kx, axis=1, mode="reflect")
    return ndimage.convolve1d(out, ky, axis=0, mode="reflect")


def terrain_features(
    dem: np.ndarray, scales_m=(30, 100, 300), *, pixel_size_m: float = 10.0
) -> dict[str, np.ndarray]:
    """Slope, structure-tensor coherence and |largest Hessian eigenvalue| per scale."""
    out = {}
    for L in scales_m:
        g, dg, d2g = gauss_kernels(L / 2.0 / pixel_size_m)
        gx, gy = separable(dem, dg, g), separable(dem, g, dg)
        hxx, hyy, hxy = (
            separable(dem, d2g, g),
            separable(dem, g, d2g),
            separable(dem, dg, dg),
        )
        out[f"slope{L}"] = np.degrees(np.arctan(np.hypot(gx, gy) / pixel_size_m))

        gr, _, _ = gauss_kernels(L / pixel_size_m)
        jxx, jyy, jxy = (
            separable(gx * gx, gr, gr),
            separable(gy * gy, gr, gr),
            separable(gx * gy, gr, gr),
        )
        root = np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy**2)
        out[f"coh{L}"] = (root / (jxx + jyy + _EPS)) ** 2

        half, rad = 0.5 * (hxx + hyy), np.sqrt(0.25 * (hxx - hyy) ** 2 + hxy**2)
        out[f"curv{L}"] = np.maximum(np.abs(half + rad), np.abs(half - rad)) / pixel_size_m**2
    return {k: v.astype(np.float32) for k, v in out.items()}


def block_summaries(a: np.ndarray, f: int = 10) -> dict[str, np.ndarray]:
    """max, p90 and population std of each f x f block (shape must divide by f)."""
    h, w = a.shape
    if h % f or w % f:
        raise ValueError(f"shape {a.shape} is not a multiple of {f}")
    b = (
        np.asarray(a, dtype=np.float64)
        .reshape(h // f, f, w // f, f)
        .transpose(0, 2, 1, 3)
        .reshape(h // f, w // f, f * f)
    )
    return {
        "max": np.nanmax(b, axis=2).astype(np.float32),
        "p90": np.nanpercentile(b, 90, axis=2).astype(np.float32),
        "stdDev": np.nanstd(b, axis=2).astype(np.float32),
    }


def terrain_band_names(scales_m=(30, 100, 300)) -> list[str]:
    """Band names of the 100 m export, in a fixed order."""
    return [f"{k}{L}_{s}" for L in scales_m for k in TERRAIN_KINDS for s in SUMMARIES]


def load_exports(
    paths, ref_transform, shape, n_bands: int, *, pixel_size_m: float = 100.0
) -> np.ndarray:
    """Place exported pieces (EPSG:32611, 100 m, same band order) on the reference grid.

    Pixels no piece covers stay NaN. Raises if a piece is not aligned with the grid.
    """
    import rasterio

    cube = np.full((n_bands, *shape), np.nan, dtype=np.float32)
    for p in sorted(Path(x) for x in paths):
        with rasterio.open(p) as src:
            t = src.transform
            if src.crs is None or src.crs.to_epsg() != 32611:
                raise ValueError(f"{p.name}: CRS {src.crs}, expected EPSG:32611")
            if abs(t.a - pixel_size_m) > 1e-6 or abs(t.e + pixel_size_m) > 1e-6 or t.b or t.d:
                raise ValueError(f"{p.name}: pixel size {t.a} x {t.e}")
            c0 = (t.c - ref_transform.c) / pixel_size_m
            r0 = (ref_transform.f - t.f) / pixel_size_m
            if abs(c0 - round(c0)) > 1e-6 or abs(r0 - round(r0)) > 1e-6:
                raise ValueError(f"{p.name}: offset ({c0}, {r0}) pixels is not an integer")
            if src.count != n_bands:
                raise ValueError(f"{p.name}: {src.count} bands, expected {n_bands}")
            c0, r0 = int(round(c0)), int(round(r0))
            a = src.read(masked=True).astype(np.float32).filled(np.nan)
            rs, cs = max(r0, 0), max(c0, 0)
            re, ce = min(r0 + src.height, shape[0]), min(c0 + src.width, shape[1])
            if re > rs and ce > cs:
                cube[:, rs:re, cs:ce] = a[:, rs - r0 : re - r0, cs - c0 : ce - c0]
    return cube
