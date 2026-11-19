"""Tests for the cross-fitting groups (v7)."""

import numpy as np
import pandas as pd

from gems.crossfit import crossfit_groups
from gems.folds import hidden_mask, make_fold_plan
from gems.packages import fault_packages, package_table


def _world(seed=0, shape=(120, 150)):
    rng = np.random.default_rng(seed)
    faults = np.zeros(shape)
    for _ in range(25):
        r, c = rng.integers(5, shape[0] - 5), rng.integers(5, shape[1] - 25)
        faults[r, c : c + rng.integers(3, 20)] = 1
    valid = np.ones(shape, dtype=bool)
    valid[:, :10] = False  # an edge outside the area
    labels = fault_packages(faults)
    plan = make_fold_plan(labels, package_table(labels), block_size_px=10, n_splits=5)
    return labels, valid, plan


def test_every_valid_pixel_gets_a_group():
    labels, valid, plan = _world()
    g = crossfit_groups(plan, valid)
    assert g.shape == valid.shape and g.dtype == np.int8
    assert (g[valid] >= 0).all() and (g[valid] < 5).all()
    assert (g[~valid] == -1).all()


def test_blocks_with_packages_keep_their_fold():
    labels, valid, plan = _world(1)
    g = crossfit_groups(plan, valid)
    b = plan.block_size_px
    for blk, f in plan.block_fold.items():
        r, c = divmod(blk, plan.n_block_cols)
        cell = g[r * b : (r + 1) * b, c * b : (c + 1) * b]
        v = valid[r * b : (r + 1) * b, c * b : (c + 1) * b]
        assert (cell[v] == f).all()
    # so in fold k every hidden pixel inside its package's block lies in group k
    # (only the tails that cross into another block can fall in another group)
    rows, cols = np.nonzero(labels)
    own_block = plan.block_of(rows, cols) == plan.package_block[labels[rows, cols]]
    for k in range(5):
        hid = hidden_mask(labels, plan, k)[rows, cols] & valid[rows, cols] & own_block
        assert (g[rows[hid], cols[hid]] == k).all()


def test_groups_are_balanced_and_reproducible():
    labels, valid, plan = _world(2)
    g = crossfit_groups(plan, valid, seed=7)
    share = pd.Series(g[valid]).value_counts(normalize=True)
    assert share.max() - share.min() < 0.1
    assert np.array_equal(g, crossfit_groups(plan, valid, seed=7))
