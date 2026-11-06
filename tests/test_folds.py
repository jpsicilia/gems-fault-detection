"""Tests for the spatial folds. Small maps you can draw on paper."""

import numpy as np
import pytest
from scipy import ndimage

from gems.folds import (
    ceiling_distances,
    crossing_shares,
    fold_summary,
    hidden_mask,
    hidden_to_visible_distances,
    make_fold_plan,
    package_nearest_distances,
    pixel_folds,
    score_folds,
    training_target,
)
from gems.packages import fault_packages, package_table


def _dilate(mask, px=2):
    return ndimage.binary_dilation(mask, structure=np.ones((3, 3), bool), iterations=px)


def _map_with_four_packages():
    """40 x 40 map, 10 x 10 px blocks; one short fault in four different blocks."""
    g = np.zeros((40, 40), dtype=np.float32)
    g[2, 2:6] = 1  # block (0, 0)
    g[2, 32:36] = 1  # block (0, 3)
    g[32, 2:6] = 1  # block (3, 0)
    g[32, 32:38] = 1  # block (3, 3), the largest
    labels = fault_packages(g)
    return labels, package_table(labels)


def test_each_package_gets_exactly_one_fold():
    labels, table = _map_with_four_packages()
    plan = make_fold_plan(labels, table, block_size_px=10, n_splits=2)
    folds = plan.package_fold[1:]
    assert set(folds) <= {0, 1}
    assert plan.package_fold[0] == -1


def test_folds_are_balanced_by_fault_pixels():
    labels, table = _map_with_four_packages()  # sizes 6, 4, 4, 4
    plan = make_fold_plan(labels, table, block_size_px=10, n_splits=2)
    summary = fold_summary(labels, plan)
    assert sorted(summary["fault_pixels"]) == [8, 10]  # 6+4 vs 4+4


def test_same_seed_same_plan():
    labels, table = _map_with_four_packages()
    a = make_fold_plan(labels, table, block_size_px=10, n_splits=2, seed=1)
    b = make_fold_plan(labels, table, block_size_px=10, n_splits=2, seed=1)
    assert np.array_equal(a.package_fold, b.package_fold)


def test_too_few_blocks_raises():
    labels, table = _map_with_four_packages()
    with pytest.raises(ValueError):
        make_fold_plan(labels, table, block_size_px=10, n_splits=5)


def test_package_crossing_a_border_is_hidden_whole():
    g = np.zeros((20, 40), dtype=np.float32)
    g[5, 6:16] = 1  # cols 6-15 cross the border at col 10; centroid col 10.5
    g[5, 30:33] = 1  # second package, block (0, 3)
    g[15, 22:24] = 1  # third package, block (1, 2)
    labels = fault_packages(g)
    plan = make_fold_plan(labels, package_table(labels), block_size_px=10, n_splits=2)
    k = plan.package_fold[labels[5, 6]]
    hidden = hidden_mask(labels, plan, k)
    assert hidden[5, 6:16].all()  # both sides of the border are hidden
    target = training_target(labels, plan, k)
    assert target[5, 6:16].sum() == 0  # D3: hidden packages are 0 in training


def test_crossing_shares_counts_pixels_outside_the_package_block():
    g = np.zeros((20, 40), dtype=np.float32)
    g[5, 6:16] = 1  # 10 px, centroid col 10.5 -> block (0, 1); cols 6-9 outside
    g[5, 30:33] = 1
    g[15, 22:24] = 1
    labels = fault_packages(g)
    plan = make_fold_plan(labels, package_table(labels), block_size_px=10, n_splits=2)
    shares = crossing_shares(labels, plan)
    assert shares["other_block"] == pytest.approx(4 / 15)
    # block (0, 0) holds no package, so it belongs to no fold: counted as other fold
    assert shares["other_fold"] == pytest.approx(4 / 15)


def test_floor_distance_between_packages():
    g = np.zeros((10, 20), dtype=np.float32)
    g[2, 0:3] = 1
    g[2, 7:10] = 1  # gap of 4 empty px -> 500 m
    labels = fault_packages(g)
    d = package_nearest_distances(labels)
    assert d[1] == pytest.approx(500.0)
    assert d[2] == pytest.approx(500.0)


def test_cv_distance_hidden_to_visible():
    labels, table = _map_with_four_packages()
    plan = make_fold_plan(labels, table, block_size_px=10, n_splits=2)
    d = hidden_to_visible_distances(labels, plan)
    assert np.isnan(d[0])
    # every package is hidden once and has a visible fault in another block
    assert np.all(d[1:] >= 100 * 26)  # blocks of faults are >= 26 px apart


def test_ceiling_excludes_fault_pixels_and_invalid_area():
    faults = np.zeros((5, 5), dtype=bool)
    faults[2, 2] = True
    valid = np.ones((5, 5), dtype=bool)
    valid[0, :] = False
    d = ceiling_distances(faults, valid)
    assert d.size == 25 - 5 - 1
    assert d.min() == pytest.approx(100.0)


def test_score_perfect_prediction_is_one():
    labels, table = _map_with_four_packages()
    plan = make_fold_plan(labels, table, block_size_px=10, n_splits=2)
    preds = [hidden_mask(labels, plan, k).astype(float) for k in range(2)]
    _, pooled = score_folds(preds, labels, plan)
    assert pooled == pytest.approx(1.0, abs=1e-6)


def test_predicting_visible_faults_is_neither_rewarded_nor_punished():
    labels, table = _map_with_four_packages()
    plan = make_fold_plan(labels, table, block_size_px=10, n_splits=2)
    preds = [(labels > 0).astype(float) for _ in range(2)]  # all known faults
    _, pooled = score_folds(preds, labels, plan)
    assert pooled == pytest.approx(1.0, abs=1e-6)  # visible pixels are excluded


def test_halo_around_visible_faults_is_punished():
    """The D4 correction: a halo next to a visible fault is a full FP."""
    labels, table = _map_with_four_packages()
    plan = make_fold_plan(labels, table, block_size_px=10, n_splits=2)
    preds = []
    for k in range(2):
        hidden = hidden_mask(labels, plan, k)
        visible = (labels > 0) & ~hidden
        halo = _dilate(visible) & ~visible
        preds.append((hidden | halo).astype(float))
    _, pooled = score_folds(preds, labels, plan)
    assert pooled < 0.9


def test_score_rejects_wrong_number_of_predictions():
    labels, table = _map_with_four_packages()
    plan = make_fold_plan(labels, table, block_size_px=10, n_splits=2)
    with pytest.raises(ValueError):
        score_folds([np.zeros(labels.shape)], labels, plan)


def test_pixel_folds_is_minus_one_off_faults():
    labels, table = _map_with_four_packages()
    plan = make_fold_plan(labels, table, block_size_px=10, n_splits=2)
    folds = pixel_folds(labels, plan)
    assert (folds[labels == 0] == -1).all()
