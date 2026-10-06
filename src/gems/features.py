"""Conversion between raster stacks and the tabular form used by scikit-learn models."""

from __future__ import annotations

import numpy as np


def raster_to_table(
    stack: np.ndarray, mask: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Flatten a (bands, rows, cols) stack into (n_pixels, bands).

    Pixels with any NaN band are dropped, as are pixels outside the optional mask.

    Returns:
        (X, flat_index) where flat_index locates each row of X in the 2-D grid.
    """
    bands, rows, cols = stack.shape
    flat = stack.reshape(bands, -1).T
    keep = ~np.isnan(flat).any(axis=1)
    if mask is not None:
        keep &= mask.reshape(-1).astype(bool)
    idx = np.flatnonzero(keep)
    return flat[idx], idx


def table_to_raster(
    values: np.ndarray, flat_index: np.ndarray, shape: tuple[int, int]
) -> np.ndarray:
    """Put per-pixel values back on the 2-D grid; pixels without a value are NaN."""
    out = np.full(shape[0] * shape[1], np.nan, dtype=np.float32)
    out[flat_index] = values
    return out.reshape(shape)
