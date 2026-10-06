"""Spatial block cross-validation.

Temporary solution until mapvalid provides AOA and kNNDM. Blocks are square
groups of pixels; use the block ids as `groups` in scikit-learn's GroupKFold so
that neighbouring pixels never end up split between training and test.
"""

from __future__ import annotations

import numpy as np


def block_ids(shape: tuple[int, int], block_size_px: int) -> np.ndarray:
    """Integer block id for every pixel of a raster with the given (rows, cols) shape."""
    if block_size_px < 1:
        raise ValueError("block_size_px must be >= 1")
    rows, cols = np.indices(shape)
    n_block_cols = int(np.ceil(shape[1] / block_size_px))
    return (rows // block_size_px) * n_block_cols + (cols // block_size_px)
