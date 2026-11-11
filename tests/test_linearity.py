"""Tests for the linearity features, on shapes whose answer is known."""

import numpy as np

from gems.linearity import linearity_features, nearest_fill


def _grid(n=81):
    y, x = np.mgrid[:n, :n].astype(float)
    return y, x


def test_straight_edge_is_coherent_and_oriented():
    _, x = _grid()
    edge = np.tanh((x - 40) / 2.0)  # vertical edge: gradient along x
    f = linearity_features(edge, 300, pixel_size_m=100)
    c = slice(30, 50)
    assert f["coh"][c, c].mean() > 0.9
    assert np.abs(f["cos2"][c, 40].mean() - 1.0) < 0.05  # gradient along x -> 2θ = 0
    assert np.abs(f["sin2"][c, 40]).mean() < 0.05


def test_rotated_edge_flips_cos2():
    y, _ = _grid()
    edge = np.tanh((y - 40) / 2.0)  # horizontal edge: gradient along y -> 2θ = 180°
    f = linearity_features(edge, 300, pixel_size_m=100)
    assert np.abs(f["cos2"][30:50, 40].mean() + 1.0) < 0.05


def test_noise_has_low_coherence():
    rng = np.random.default_rng(0)
    f = linearity_features(rng.normal(size=(81, 81)), 300, pixel_size_m=100)
    assert f["coh"][10:-10, 10:-10].mean() < 0.4


def test_valley_and_ridge_signs():
    _, x = _grid()
    valley = (x - 40) ** 2 / 100.0  # curves up across, flat along
    ridge = -valley
    fv = linearity_features(valley, 300, pixel_size_m=100)
    fr = linearity_features(ridge, 300, pixel_size_m=100)
    assert fv["hes"][30:50, 30:50].mean() > 0.9
    assert fr["hes"][30:50, 30:50].mean() < -0.9


def test_bowl_is_not_a_line():
    y, x = _grid()
    bowl = ((x - 40) ** 2 + (y - 40) ** 2) / 100.0  # same curvature both ways
    f = linearity_features(bowl, 300, pixel_size_m=100)
    assert np.abs(f["hes"][35:45, 35:45]).mean() < 0.1


def test_nan_is_kept_and_does_not_spread():
    _, x = _grid()
    a = np.tanh((x - 40) / 2.0)
    a[:, :10] = np.nan
    f = linearity_features(a, 300, pixel_size_m=100)
    assert np.isnan(f["coh"][:, :10]).all()
    assert np.isfinite(f["coh"][:, 10:]).all()


def test_nearest_fill():
    a = np.array([[1.0, np.nan, 3.0]])
    assert np.array_equal(nearest_fill(a)[0, [0, 2]], [1.0, 3.0])
    assert np.isfinite(nearest_fill(a)).all()
