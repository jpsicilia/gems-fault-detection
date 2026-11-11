"""Tests for the linearity features, on shapes whose answer is known."""

import numpy as np
from scipy import ndimage

from gems.linearity import linearity_features, masked_derivatives, nearest_fill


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


# --- v4b: mask-aware filters and intensity -----------------------------------


def test_mask_aware_equals_plain_away_from_edges():
    rng = np.random.default_rng(3)
    a = ndimage.gaussian_filter(rng.normal(size=(120, 120)), 2)
    p = linearity_features(a, 1000, pixel_size_m=100)
    q = linearity_features(a, 1000, pixel_size_m=100, mask_aware=True)
    c = slice(40, 80)  # far from the raster border at this scale
    for k in ("coh", "hes"):
        assert np.abs(p[k][c, c] - q[k][c, c]).mean() < 0.01


def test_masked_derivatives_of_a_constant_are_zero_at_the_edge():
    a = np.full((60, 60), 5.0)
    m = np.ones_like(a)
    m[:, :25] = 0
    a[m == 0] = np.nan
    for d in masked_derivatives(a, m, 4.0):
        assert np.abs(d[:, 25:]).max() < 1e-8


def test_mask_aware_cuts_the_edge_orientation_bias():
    """Edge-cut isotropic noise: nearest fill draws stripes, mask-aware should not."""
    near, masked = [], []
    for seed in range(12):
        f = ndimage.gaussian_filter(np.random.default_rng(seed).normal(size=(201, 201)), 2)
        f[:, :100] = np.nan
        band = (slice(40, 160), slice(100, 104))
        near.append(np.nanmean(linearity_features(f, 1000)["cos2"][band]))
        masked.append(np.nanmean(linearity_features(f, 1000, mask_aware=True)["cos2"][band]))
    assert np.mean(near) < -0.4  # the stripes: gradients forced along the edge
    assert abs(np.mean(masked)) < 0.5 * abs(np.mean(near))


def test_mask_aware_keeps_a_cut_edge_oriented():
    _, x = _grid()
    a = np.tanh((x - 40) / 2.0)
    a[:20, :] = np.nan  # the area ends above the edge's middle
    f = linearity_features(a, 300, pixel_size_m=100, mask_aware=True)
    assert np.abs(f["cos2"][25:60, 40].mean() - 1.0) < 0.05
    assert np.isnan(f["coh"][:20]).all()


def test_intensity_scales_with_the_signal_ratios_do_not():
    _, x = _grid()
    valley = (x - 40) ** 2 / 100.0 + np.tanh((x - 40) / 3.0)
    f1 = linearity_features(valley, 300, intensity=True, mask_aware=True)
    f2 = linearity_features(2 * valley, 300, intensity=True, mask_aware=True)
    c = (slice(30, 50), slice(30, 50))
    assert np.allclose(f2["tr"][c], 4 * f1["tr"][c], rtol=1e-3)
    assert np.allclose(f2["lmax"][c], 2 * f1["lmax"][c], rtol=1e-3)
    assert np.allclose(f2["coh"][c], f1["coh"][c], atol=1e-4)
    assert "tr" not in linearity_features(valley, 300)


def test_min_coverage_blanks_only_near_the_edge():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(100, 100))
    a[:, :30] = np.nan
    f = linearity_features(a, 300, mask_aware=True, min_coverage=0.9)
    assert np.isnan(f["coh"][:, :30]).all()
    assert np.isnan(f["coh"][50, 30])  # right at the edge: half the window is outside
    assert np.isfinite(f["coh"][20:80, 45:85]).all()
