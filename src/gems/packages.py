"""Fault packages: the unit that the spatial CV hides.

A *package* is a group of known-fault pixels that must be hidden together.
Two fault pixels belong to the same package when they are linked by a chain
of fault pixels in which every step is at most ``merge_dist_m`` apart.

Why 300 m: the competition metric gives credit to a prediction up to 300 m
from a fault. If a visible fault sat closer than that to a hidden one, the
model's predictions around the visible fault would earn free credit on the
hidden one, and its label would leak into the training set. Pixels that touch
(including diagonals, 141 m apart) are always within 300 m, so classic
8-connected pieces are merged automatically.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

__all__ = ["fault_packages", "package_table"]


def _fault_mask(faults: np.ndarray) -> np.ndarray:
    """Boolean fault mask; NaN counts as 'no fault'."""
    return np.nan_to_num(faults.astype(np.float64), nan=0.0) > 0.5


def fault_packages(
    faults: np.ndarray,
    *,
    merge_dist_m: float = 300.0,
    pixel_size_m: float = 100.0,
) -> np.ndarray:
    """Label fault packages in a fault raster.

    Parameters
    ----------
    faults
        2-D array, 1 = known fault, 0 = no known fault, NaN = outside the area.
    merge_dist_m
        Pixels whose centres are at most this far apart are linked. The link
        is transitive (A-B and B-C puts A, B and C in one package).
    pixel_size_m
        Pixel side in metres.

    Returns
    -------
    np.ndarray
        int32 array with the same shape: 0 = no fault, 1..n = package id.
        Ids are ordered by size, so package 1 is the largest.
    """
    if faults.ndim != 2:
        raise ValueError(f"faults must be 2-D, got shape {faults.shape}")

    mask = _fault_mask(faults)
    labels = np.zeros(mask.shape, dtype=np.int32)
    rows, cols = np.nonzero(mask)
    n = rows.size
    if n == 0:
        return labels

    # Pixel centres in metres. The raster origin does not matter for distances.
    xy = np.column_stack([cols, rows]).astype(np.float64) * pixel_size_m

    # Every pair of fault pixels within merge_dist_m becomes an edge of a graph.
    # The small tolerance keeps exact distances (e.g. 300.0) inside the radius.
    pairs = cKDTree(xy).query_pairs(r=merge_dist_m + 1e-6, output_type="ndarray")
    graph = coo_matrix(
        (np.ones(len(pairs), dtype=np.int8), (pairs[:, 0], pairs[:, 1])),
        shape=(n, n),
    )
    n_comp, comp = connected_components(graph, directed=False)

    # Renumber so that package 1 is the largest (ties keep a stable order).
    sizes = np.bincount(comp, minlength=n_comp)
    order = np.argsort(-sizes, kind="stable")
    rank = np.empty(n_comp, dtype=np.int32)
    rank[order] = np.arange(1, n_comp + 1, dtype=np.int32)

    labels[rows, cols] = rank[comp]
    return labels


def package_table(labels: np.ndarray, *, pixel_size_m: float = 100.0) -> pd.DataFrame:
    """One row per package: size, centroid and extent.

    Columns
    -------
    package : package id (as in ``labels``)
    n_pixels : number of fault pixels
    share : fraction of all fault pixels in this package
    centroid_row, centroid_col : mean pixel position (used to assign blocks)
    extent_km : longest side of the package's bounding box, in km
    """
    rows, cols = np.nonzero(labels)
    df = pd.DataFrame({"package": labels[rows, cols], "row": rows, "col": cols})
    table = (
        df.groupby("package")
        .agg(
            n_pixels=("row", "size"),
            centroid_row=("row", "mean"),
            centroid_col=("col", "mean"),
            row_min=("row", "min"),
            row_max=("row", "max"),
            col_min=("col", "min"),
            col_max=("col", "max"),
        )
        .reset_index()
    )
    side_px = (
        np.maximum(table["row_max"] - table["row_min"], table["col_max"] - table["col_min"]) + 1
    )
    table["extent_km"] = side_px * pixel_size_m / 1000.0
    table["share"] = table["n_pixels"] / table["n_pixels"].sum()
    cols_out = [
        "package",
        "n_pixels",
        "share",
        "centroid_row",
        "centroid_col",
        "extent_km",
    ]
    return table[cols_out].sort_values("package").reset_index(drop=True)
