"""Tests for spaced selection."""

import numpy as np

from gems.spacing import indices_to_map, spaced_order


def _pairwise_min_px(idx, width):
    r, c = np.divmod(idx, width)
    pts = np.column_stack([r, c]).astype(float)
    d = np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1))
    d[np.diag_indices_from(d)] = np.inf
    return d.min()


def test_r0_is_plain_top_n():
    rng = np.random.default_rng(0)
    s = rng.uniform(size=(20, 20)).astype(np.float32)
    among = np.ones_like(s, dtype=bool)
    idx = spaced_order(s, among, 10, 0)
    assert set(idx) == set(np.argsort(-s.ravel())[:10])


def test_accepted_pixels_are_at_least_r_apart():
    rng = np.random.default_rng(1)
    s = rng.uniform(size=(60, 60)).astype(np.float32)
    among = np.ones_like(s, dtype=bool)
    idx = spaced_order(s, among, 80, 3)
    assert len(idx) == 80
    assert _pairwise_min_px(idx, 60) >= 3


def test_highest_pixel_is_taken_first_and_its_neighbour_is_blocked():
    s = np.zeros((10, 10), dtype=np.float32)
    s[5, 5] = 1.0
    s[5, 6] = 0.9  # 1 px away: blocked with r = 2
    s[5, 8] = 0.8  # 3 px away: allowed
    among = np.ones_like(s, dtype=bool)
    idx = spaced_order(s, among, 3, 2)
    assert list(idx) == [55, 58]  # only two candidates survive


def test_budget_runs_out_gracefully():
    s = np.ones((5, 5), dtype=np.float32)
    among = np.ones_like(s, dtype=bool)
    idx = spaced_order(s, among, 1000, 10)  # one pixel blocks everything
    assert len(idx) == 1


def test_suppressed_and_excluded_pixels_are_never_selected():
    s = np.ones((6, 6), dtype=np.float32)
    s[0, :] = 0.0  # suppressed
    among = np.ones_like(s, dtype=bool)
    among[:, 0] = False  # e.g. known faults
    idx = spaced_order(s, among, 100, 0)
    r, c = np.divmod(idx, 6)
    assert (r != 0).all() and (c != 0).all()


def test_edges_do_not_wrap_around():
    s = np.zeros((4, 10), dtype=np.float32)
    s[0, 9] = 1.0  # end of row 0
    s[1, 0] = 0.9  # start of row 1: far in space, adjacent in memory
    among = np.ones_like(s, dtype=bool)
    idx = spaced_order(s, among, 2, 2)
    assert len(idx) == 2


def test_prefix_property():
    rng = np.random.default_rng(2)
    s = rng.uniform(size=(40, 40)).astype(np.float32)
    among = np.ones_like(s, dtype=bool)
    big = spaced_order(s, among, 60, 2)
    small = spaced_order(s, among, 20, 2)
    assert np.array_equal(big[:20], small)


def test_indices_to_map():
    valid = np.ones((3, 3), dtype=bool)
    valid[0, 0] = False
    m = indices_to_map(np.array([4, 8]), (3, 3), valid)
    assert m[1, 1] == 1 and m[2, 2] == 1 and m[0, 1] == 0 and np.isnan(m[0, 0])
