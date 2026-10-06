"""Tests for spatial blocks and raster/table conversion."""

import numpy as np

from gems.cv import block_ids
from gems.features import raster_to_table, table_to_raster


def test_block_ids_count_and_shape():
    ids = block_ids((100, 120), block_size_px=50)
    assert ids.shape == (100, 120)
    assert len(np.unique(ids)) == 2 * 3


def test_neighbouring_pixels_share_a_block():
    ids = block_ids((100, 100), block_size_px=50)
    assert ids[10, 10] == ids[11, 11]
    assert ids[10, 10] != ids[60, 60]


def test_table_roundtrip_drops_nan_pixels():
    stack = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    stack[1, 0, 0] = np.nan
    X, idx = raster_to_table(stack)
    assert X.shape == (11, 2)
    back = table_to_raster(X[:, 0], idx, (3, 4))
    assert np.isnan(back[0, 0])
    np.testing.assert_array_equal(back[1:], stack[0, 1:])
