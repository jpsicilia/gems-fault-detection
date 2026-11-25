"""Tests for rank blending (no torch needed)."""

import numpy as np
import pytest

from gems.blend import rank01, rank_blend


def test_rank01_keeps_order_and_ties():
    p = np.array([[0.1, 0.5], [0.5, np.nan]])
    valid = np.array([[True, True], [True, False]])
    r = rank01(p, valid)
    assert r[0, 0] < r[0, 1] == r[1, 0] and np.isnan(r[1, 1])
    assert r[valid].max() == pytest.approx(5 / 6)  # mean rank of the tie (2.5) over 3


def test_blend_ends_keep_each_model_order():
    rng = np.random.default_rng(0)
    a, b = rng.random((20, 30)), rng.random((20, 30)) * 100
    valid = np.ones((20, 30), bool)
    valid[:, :3] = False
    for w, ref in ((0.0, b), (1.0, a)):
        blend = rank_blend(a, b, valid, w)
        assert np.array_equal(np.argsort(blend[valid]), np.argsort(ref[valid]))
        assert np.isnan(blend[~valid]).all()
    mid = rank_blend(a, b, valid, 0.5)
    assert np.allclose(mid[valid], 0.5 * rank01(a, valid)[valid] + 0.5 * rank01(b, valid)[valid])
    with pytest.raises(ValueError):
        rank_blend(a, b, valid, 1.5)
