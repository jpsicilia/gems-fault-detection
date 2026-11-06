"""Tests for fault packages. Every case can be checked by hand on paper.

Pixels are 100 m. Two pieces with k empty pixels between them have their
nearest centres (k + 1) * 100 m apart.
"""

import numpy as np
import pytest

from gems.packages import fault_packages, package_table


def _grid(shape=(10, 12)):
    return np.zeros(shape, dtype=np.float32)


def test_empty_raster_has_no_packages():
    labels = fault_packages(_grid())
    assert labels.max() == 0


def test_diagonal_neighbours_are_one_package():
    g = _grid()
    g[0, 0] = g[1, 1] = 1  # 141 m apart
    labels = fault_packages(g)
    assert labels[0, 0] == labels[1, 1] == 1


def test_gap_of_two_pixels_merges():
    g = _grid()
    g[5, 0:3] = 1  # cols 0-2
    g[5, 5:8] = 1  # cols 5-7 -> col 2 to col 5 = 300 m
    labels = fault_packages(g)
    assert labels.max() == 1


def test_gap_of_three_pixels_stays_separate():
    g = _grid()
    g[5, 0:3] = 1  # cols 0-2
    g[5, 6:9] = 1  # cols 6-8 -> 400 m
    labels = fault_packages(g)
    assert labels.max() == 2


def test_distance_is_euclidean_not_chebyshev():
    g = _grid()
    g[0, 0] = g[2, 2] = 1  # sqrt(200^2 + 200^2) = 283 m -> merge
    g[6, 0] = g[9, 3] = 1  # sqrt(300^2 + 300^2) = 424 m -> separate
    labels = fault_packages(g)
    assert labels[0, 0] == labels[2, 2]
    assert labels[6, 0] != labels[9, 3]


def test_merging_is_transitive():
    g = _grid()
    g[0, 0] = g[0, 3] = g[0, 6] = 1  # A-B 300 m, B-C 300 m, A-C 600 m
    labels = fault_packages(g)
    assert labels.max() == 1


def test_ids_are_ordered_by_size():
    g = _grid()
    g[0, 0:2] = 1  # small (2 px)
    g[8, 0:6] = 1  # large (6 px)
    labels = fault_packages(g)
    assert labels[8, 0] == 1
    assert labels[0, 0] == 2


def test_nan_is_not_a_fault():
    g = _grid()
    g[:, :] = np.nan
    g[3, 3] = 1
    labels = fault_packages(g)
    assert labels.max() == 1
    assert (labels > 0).sum() == 1


def test_merge_distance_is_a_parameter():
    g = _grid()
    g[5, 0:3] = 1
    g[5, 6:9] = 1  # 400 m apart
    assert fault_packages(g, merge_dist_m=400).max() == 1


def test_rejects_non_2d_input():
    with pytest.raises(ValueError):
        fault_packages(np.zeros((2, 2, 2)))


def test_package_table_sizes_centroids_and_extent():
    g = _grid()
    g[8, 0:6] = 1  # package 1: 6 px, centroid col 2.5, extent 600 m
    g[0, 0:2] = 1  # package 2: 2 px
    table = package_table(fault_packages(g))
    assert list(table["package"]) == [1, 2]
    assert list(table["n_pixels"]) == [6, 2]
    assert table.loc[0, "centroid_row"] == 8
    assert table.loc[0, "centroid_col"] == pytest.approx(2.5)
    assert table.loc[0, "extent_km"] == pytest.approx(0.6)
    assert table["share"].sum() == pytest.approx(1.0)
