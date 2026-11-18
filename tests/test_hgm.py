"""Tests for the HGM-ridge features (edges of buried bodies)."""

import numpy as np

from gems.hgm import hgm_features


def _contact(n=80, x0=40, width=2.0):
    _, x = np.mgrid[:n, :n].astype(float)
    return 10.0 * np.tanh((x - x0) / width)  # a vertical contact at column 40


def test_hgm_peaks_on_the_contact():
    f = hgm_features(_contact(), 300, pixel_size_m=100)
    row = f["hgm"][40]
    assert np.argmax(row) in (39, 40, 41)
    assert row[40] > 3 * row[20]


def test_ridge_pixels_sit_on_the_contact_and_distance_grows_away():
    f = hgm_features(_contact(), 300, pixel_size_m=100)
    rows = slice(15, 65)
    assert (f["rcount"][rows, 39:42].max(axis=1) >= 2).all()  # the contact is a ridge
    d = f["dridge"][40]
    assert d[39:42].min() == 0.0
    assert d[30] > d[36] > 0 and d[50] > d[44] > 0  # grows away from the contact
    assert abs(d[30] - 1000.0) <= 100.0  # about 10 pixels of 100 m


def test_ridge_strength_is_largest_on_the_contact():
    f = hgm_features(_contact(), 300, pixel_size_m=100)
    r = f["ridge"][40]
    assert r[39:42].max() > 5 * r[10:25].max()


def test_a_ramp_has_no_ridge():
    _, x = np.mgrid[:60, :60].astype(float)
    f = hgm_features(0.5 * x, 300, pixel_size_m=100)
    inner = (slice(10, 50), slice(10, 50))
    assert np.allclose(f["hgm"][inner], 0.5 / 100, rtol=1e-3)
    assert (f["rcount"][inner] < 2).all()


def test_nan_stays_nan_and_fill_makes_no_ridges_outside():
    a = _contact()
    a[:, :10] = np.nan
    f = hgm_features(a, 300, pixel_size_m=100)
    for k in ("hgm", "ridge", "rcount", "dridge"):
        assert np.isnan(f[k][:, :10]).all()
        assert np.isfinite(f[k][:, 10:]).all()


def test_units_hgm_in_field_units_per_metre():
    _, x = np.mgrid[:200, :200].astype(float)
    f = hgm_features(2.0 * x, 1000, pixel_size_m=50)  # 2 units per 50 m pixel, sigma 10 px
    assert np.allclose(f["hgm"][60:140, 60:140], 2.0 / 50, rtol=1e-3)
