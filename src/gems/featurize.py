"""Feature stack for pixel models (LightGBM v1).

For every band, six features per pixel:

- ``raw``: the band itself
- ``mean1k``, ``mean3k``: neighbourhood means over ~1 km and ~3 km boxes
- ``std1k``: neighbourhood standard deviation over ~1 km
- ``anom3k``: ``raw - mean3k`` (how unusual the pixel is for its area)
- ``grad``: gradient magnitude (how fast the band changes here)

No feature uses the fault labels, so nothing about known faults (visible or
hidden) can leak into the model. Proximity-to-known-fault features are left
out on purpose (see the 2026-11-09 decision).

The stack is stored *feature-major*, shape ``(n_features, n_valid)``, as a
memory-mapped ``.npy`` on disk: each feature is contiguous, so training rows
and prediction chunks are cheap to read, and RAM stays low.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import rasterio
from scipy import ndimage

from gems.baselines import gradient_magnitude

__all__ = [
    "read_bands",
    "nan_box_mean",
    "nan_box_std",
    "build_feature_stack",
    "load_feature_stack",
]

SUFFIXES = ("raw", "mean1k", "mean3k", "std1k", "anom3k", "grad")


def read_bands(path: str | Path) -> tuple[np.ndarray, list[str]]:
    """All bands as float32 ``(bands, rows, cols)`` with NaN for nodata, and
    short band names (the part of each description before ' - ')."""
    with rasterio.open(path) as src:
        arr = src.read(masked=True).astype(np.float32).filled(np.nan)
        names = [
            (d.split(" - ")[0].strip() if d else f"band_{i + 1}")
            for i, d in enumerate(src.descriptions)
        ]
    return arr, names


def _box(a: np.ndarray, radius_px: int) -> np.ndarray:
    return ndimage.uniform_filter(a, size=2 * radius_px + 1, mode="constant")


def _nan_box_mean64(a: np.ndarray, radius_px: int) -> np.ndarray:
    ok = np.isfinite(a)
    s = _box(np.where(ok, a, 0.0).astype(np.float64), radius_px)
    c = _box(ok.astype(np.float64), radius_px)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(c > 1e-9, s / c, np.nan)


def nan_box_mean(a: np.ndarray, radius_px: int) -> np.ndarray:
    """Mean over a (2r+1) x (2r+1) box, ignoring NaN. NaN where the box is empty."""
    return _nan_box_mean64(a, radius_px).astype(np.float32)


def nan_box_std(a: np.ndarray, radius_px: int) -> np.ndarray:
    """Standard deviation over a (2r+1) x (2r+1) box, ignoring NaN.

    Computed as sqrt(E[x^2] - E[x]^2) in float64 after subtracting the band
    median. Without centring, a band with values ~5e4 loses the local variance
    to rounding (E[x^2] ~ 2.5e9) and the result collapses to 0.
    """
    a64 = np.asarray(a, dtype=np.float64)
    med = np.nanmedian(a64)
    c = a64 - (med if np.isfinite(med) else 0.0)
    m = _nan_box_mean64(c, radius_px)
    m2 = _nan_box_mean64(c * c, radius_px)
    return np.sqrt(np.clip(m2 - m * m, 0.0, None)).astype(np.float32)


def build_feature_stack(
    bands: np.ndarray,
    names: list[str],
    valid: np.ndarray,
    out_path: str | Path,
    *,
    pixel_size_m: float = 100.0,
) -> tuple[np.memmap, list[str]]:
    """Compute the feature stack for the valid pixels and save it to ``out_path``
    (``.npy``) plus ``<out_path>.names.json``. Returns the memmap and names."""
    out_path = Path(out_path)
    r1 = max(1, round(500 / pixel_size_m))  # ~1 km box
    r3 = max(1, round(1500 / pixel_size_m))  # ~3 km box
    flat_valid = valid.ravel()
    n_valid = int(flat_valid.sum())
    feat_names = [f"{n}__{s}" for n in names for s in SUFFIXES]
    X = np.lib.format.open_memmap(
        out_path, mode="w+", dtype=np.float32, shape=(len(feat_names), n_valid)
    )
    j = 0
    for b in range(bands.shape[0]):
        a = bands[b]
        mean3k = nan_box_mean(a, r3)
        cols = {
            "raw": a,
            "mean1k": nan_box_mean(a, r1),
            "mean3k": mean3k,
            "std1k": nan_box_std(a, r1),
            "anom3k": a - mean3k,
            "grad": gradient_magnitude(a, pixel_size_m=pixel_size_m),
        }
        for s in SUFFIXES:
            X[j] = cols[s].ravel()[flat_valid]
            j += 1
    X.flush()
    Path(f"{out_path}.names.json").write_text(json.dumps(feat_names))
    return X, feat_names


def load_feature_stack(path: str | Path) -> tuple[np.memmap, list[str]]:
    """Open a saved stack read-only (memory-mapped) with its feature names."""
    X = np.load(path, mmap_mode="r")
    names = json.loads(Path(f"{path}.names.json").read_text())
    return X, names
