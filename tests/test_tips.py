"""Tests for fault tips and end-aware suppression."""

import numpy as np

from gems.recipe import apply_recipe
from gems.tips import end_exemption, package_axes, tip_mask


def _line(shape=(60, 120), row=30, c0=20, c1=100):
    a = np.zeros(shape, dtype=np.int32)
    a[row, c0 : c1 + 1] = 1
    return a


def test_axes_of_a_horizontal_line():
    lab = _line()
    ax = package_axes(lab, pixel_size_m=100)
    ax_c, ax_r = ax["axis"]
    assert abs(abs(ax_c[1]) - 1.0) < 1e-9 and abs(ax_r[1]) < 1e-9
    assert ax["tmax"][1] - ax["tmin"][1] == 8000.0  # 81 pixels -> 80 steps of 100 m


def test_tips_are_the_last_2_km_at_both_ends():
    lab = _line()
    tips = tip_mask(lab, tip_m=2000, min_len_m=6000, pixel_size_m=100)
    row = tips[30]
    assert row[20:41].all() and row[80:101].all()  # 21 pixels = 0..2000 m from each end
    assert not row[41:80].any()  # the core stays visible
    assert tips.sum() == 42


def test_short_faults_have_no_tips():
    lab = _line(c0=50, c1=90)  # 4 km long
    assert not tip_mask(lab, tip_m=2000, min_len_m=6000).any()


def test_tips_follow_a_diagonal_fault():
    lab = np.zeros((120, 120), dtype=np.int32)
    idx = np.arange(10, 110)
    lab[idx, idx] = 1
    tips = tip_mask(lab, tip_m=2000, min_len_m=6000, pixel_size_m=100)
    assert tips[10, 10] and tips[109, 109] and not tips[60, 60]


def test_end_exemption_beyond_the_ends_not_on_the_sides():
    known = _line() > 0
    ex = end_exemption(known, d_m=1000, end_zone_m=200, cone_deg=30, pixel_size_m=100)
    assert ex[30, 105] and ex[30, 95 + 10]  # 500 m beyond the right end, on the axis
    assert ex[30, 12]  # 800 m beyond the left end
    assert ex[31, 106]  # slightly off-axis, inside the 30 degree cone
    assert not ex[35, 60]  # beside the middle of the fault
    assert not ex[35, 100]  # beside the end, at 90 degrees
    assert not ex[30, 60]  # the fault itself
    assert not ex[30, 115]  # beyond d_m


def test_apply_recipe_keeps_exempt_pixels():
    known = _line(shape=(40, 140), row=20, c0=20, c1=100) > 0
    valid = np.ones(known.shape, dtype=bool)
    pred = np.full(known.shape, 0.01, dtype=np.float32)
    pred[20, 105] = 0.9  # a continuation, 500 m beyond the end
    pred[25, 60] = 0.8  # beside the fault, 500 m away
    base = apply_recipe(pred, known, valid, frac=0.002, r_m=300)
    ex = end_exemption(known)
    kept = apply_recipe(pred, known, valid, frac=0.002, r_m=300, exempt=ex)
    assert base[20, 105] == 0 and kept[20, 105] == 1
    assert base[25, 60] == 0 and kept[25, 60] == 0
