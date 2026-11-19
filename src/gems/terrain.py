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
exported GeoTIFF pieces on the reference grid (100 m, or a nested finer grid).

v7b (the 20 m U-Net) uses four maps at 20 m instead of summaries:
``fine_features`` computes them on the 10 m grid and ``block_mean`` averages the
2 x 2 subpixels of each 20 m pixel. All four are rotation invariant, so the
90-degree rotations and flips used as augmentation leave their meaning intact.
"""

from __future__ import annotations

import warnings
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
    "FINE_BANDS",
    "FINE_INT16_SCALE",
    "NODATA_INT16",
    "fine_features",
    "block_mean",
]

TERRAIN_KINDS = ("slope", "coh", "curv")
SUMMARIES = ("max", "p90", "stdDev")  # Earth Engine's suffixes
_EPS = 1e-12

# v7b: the 20 m channels, and the factor each is multiplied by before rounding
# to int16 in the Earth Engine export (value = int16 / scale).
FINE_BANDS = ("slope30", "lap30", "relief200", "coh100")
FINE_INT16_SCALE = {"slope30": 100.0, "lap30": 1e5, "relief200": 50.0, "coh100": 1e4}
NODATA_INT16 = -32768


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
    paths,
    ref_transform,
    shape,
    n_bands: int,
    *,
    pixel_size_m: float = 100.0,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Place exported pieces (EPSG:32611, same band order) on the reference grid.

    ``shape`` and ``pixel_size_m`` describe the target grid: the reference grid
    itself (100 m) or a grid nested in it with the same origin (e.g. 20 m and
    ``shape`` 5x the reference). Without ``out``, the result is float32 and the
    pixels no piece covers stay NaN. With ``out`` (any dtype, e.g. an int16
    memmap pre-filled with a nodata value), the raw values are written into it
    and it is returned. Raises if a piece is not aligned with the grid.
    """
    import rasterio

    if out is None:
        cube = np.full((n_bands, *shape), np.nan, dtype=np.float32)
    else:
        if out.shape != (n_bands, *shape):
            raise ValueError(f"out has shape {out.shape}, expected {(n_bands, *shape)}")
        cube = out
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
            if out is None:
                a = src.read(masked=True).astype(np.float32).filled(np.nan)
            else:
                a = src.read().astype(cube.dtype, copy=False)
            rs, cs = max(r0, 0), max(c0, 0)
            re, ce = min(r0 + src.height, shape[0]), min(c0 + src.width, shape[1])
            if re > rs and ce > cs:
                cube[:, rs:re, cs:ce] = a[:, rs - r0 : re - r0, cs - c0 : ce - c0]
    return cube


def fine_features(dem: np.ndarray, *, pixel_size_m: float = 10.0) -> dict[str, np.ndarray]:
    """The four v7b channels on the DEM grid (``block_mean(a, 2)`` takes them to 20 m).

    - ``slope30``: degrees, as in ``terrain_features`` at L = 30 m (sigma_d = 15 m).
    - ``lap30``: Laplacian hxx + hyy at sigma_d = 15 m, 1/m. Signed: negative on
      a convex crest (top of a scarp), positive on a concave foot.
    - ``relief200``: dem minus its Gaussian smoothing at sigma = 200 m, metres:
      the local step of a scarp without the regional slope (global units, so
      flat areas are not exaggerated as with a per-tile z-score).
    - ``coh100``: structure-tensor coherence at L = 100 m, as in ``terrain_features``.
    """
    p = float(pixel_size_m)
    dem = np.asarray(dem, dtype=np.float64)
    g, dg, d2g = gauss_kernels(15.0 / p)
    gx, gy = separable(dem, dg, g), separable(dem, g, dg)
    slope = np.degrees(np.arctan(np.hypot(gx, gy) / p))
    lap = (separable(dem, d2g, g) + separable(dem, g, d2g)) / p**2
    gs, _, _ = gauss_kernels(200.0 / p)
    relief = dem - separable(dem, gs, gs)
    coh = terrain_features(dem, (100,), pixel_size_m=p)["coh100"]
    out = {"slope30": slope, "lap30": lap, "relief200": relief, "coh100": coh}
    return {k: np.asarray(out[k], dtype=np.float32) for k in FINE_BANDS}


def block_mean(a: np.ndarray, f: int = 2) -> np.ndarray:
    """Mean of each f x f block, ignoring NaN (shape must divide by f)."""
    h, w = a.shape
    if h % f or w % f:
        raise ValueError(f"shape {a.shape} is not a multiple of {f}")
    b = np.asarray(a, dtype=np.float64).reshape(h // f, f, w // f, f)
    with warnings.catch_warnings():  # all-NaN blocks give NaN, silently
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(b, axis=(1, 3)).astype(np.float32)
