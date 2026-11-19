"""Tests for the global Gauss-rank normalisation (v7 inputs)."""

import numpy as np
import pytest

from gems.normalize import INT8_SCALE, from_int8, gauss_rank_apply, gauss_rank_fit, to_int8


def test_output_is_standard_normal_and_monotone():
    rng = np.random.default_rng(0)
    x = rng.lognormal(sigma=2.0, size=200_000)  # heavy tail
    z = gauss_rank_apply(x, gauss_rank_fit(x))
    assert abs(z.mean()) < 0.01 and abs(z.std() - 1.0) < 0.02
    order = np.argsort(x)
    assert np.all(np.diff(z[order]) >= -1e-6)  # order is kept
    assert z.max() < 3.4 and z.min() > -3.4


def test_flat_stretches_and_nan():
    x = np.concatenate([np.zeros(70_000), np.random.default_rng(1).normal(size=30_000)])
    knots = gauss_rank_fit(x)
    assert np.all(np.diff(knots[0]) > 0)  # strictly increasing after merging
    z = gauss_rank_apply(np.array([0.0, np.nan, -np.inf, 1e9]), knots)
    assert z[1] == 0.0 and z[2] == 0.0  # missing -> 0
    assert z[3] == pytest.approx(knots[1][-1])  # beyond the last knot: held
    assert np.isfinite(z).all()


def test_constant_channel_maps_to_zero():
    knots = gauss_rank_fit(np.full(100, 7.0))
    assert np.all(gauss_rank_apply(np.array([7.0, 8.0]), knots) == 0.0)


def test_fit_uses_a_seeded_subsample():
    x = np.random.default_rng(2).normal(size=50_000)
    a = gauss_rank_fit(x, max_samples=10_000, seed=3)
    b = gauss_rank_fit(x, max_samples=10_000, seed=3)
    assert np.array_equal(a[0], b[0])
    with pytest.raises(ValueError):
        gauss_rank_fit(np.array([np.nan, np.inf]))


def test_int8_round_trip():
    z = np.array([-5.0, -1.0, 0.0, 0.5, 3.3, 9.0], dtype=np.float32)
    q = to_int8(z)
    assert q.dtype == np.int8 and q.min() >= -127 and q.max() <= 127
    back = from_int8(q)
    inside = np.abs(z) <= 127 / INT8_SCALE
    assert np.all(np.abs(back[inside] - z[inside]) <= 0.5 / INT8_SCALE + 1e-6)
