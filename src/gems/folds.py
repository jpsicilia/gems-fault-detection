"""Spatial folds for the practice exam (validation step 2).

How the CV works (decisions D1-D4, see the Notion decision page):

- D1: the unit that is hidden is a *package* (see ``gems.packages``).
- D2: the map is cut into square blocks. Each package belongs to the block of
  its centroid. Blocks are dealt into folds like cards, balancing fault pixels.
- D3: in fold k, the packages of fold k are set to 0 and stay in training.
  Hiding is done **by package**, never by block: a package that crosses into a
  neighbouring block is hidden whole.
- D4: the model of fold k predicts the whole map. It is scored with
  truth = hidden packages and exclude = visible faults (pixel-exact), and TP,
  FP and FN are summed over the folds into one DTI.

This module also measures how honest the folds are:

- ``crossing_shares``: how many fault pixels sit outside their package's block.
- distances (floor, CV, ceiling) to choose the block size without looking at
  the model error.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree

__all__ = [
    "FoldPlan",
    "make_fold_plan",
    "pixel_folds",
    "hidden_mask",
    "training_target",
    "fold_summary",
    "crossing_shares",
    "package_nearest_distances",
    "hidden_to_visible_distances",
    "ceiling_distances",
    "score_folds",
]


@dataclass(frozen=True)
class FoldPlan:
    """Which fold hides each package.

    ``package_block[p]`` and ``package_fold[p]`` give the block and the fold of
    package ``p``. Index 0 is "no fault" and holds -1.
    """

    shape: tuple[int, int]
    block_size_px: int
    n_splits: int
    package_block: np.ndarray
    package_fold: np.ndarray
    block_fold: dict[int, int]

    @property
    def n_block_cols(self) -> int:
        return int(np.ceil(self.shape[1] / self.block_size_px))

    def block_of(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        """Block id of positions given in (fractional) pixel coordinates."""
        br = np.floor(np.asarray(rows) / self.block_size_px).astype(np.int64)
        bc = np.floor(np.asarray(cols) / self.block_size_px).astype(np.int64)
        return br * self.n_block_cols + bc


def _deal_blocks(
    block_ids: np.ndarray, weights: np.ndarray, n_splits: int, seed: int
) -> dict[int, int]:
    """Deal blocks into folds like cards: heaviest first, to the lightest fold.

    Shuffling before a stable sort breaks ties between equal blocks at random,
    so the result depends on ``seed`` but is reproducible.
    """
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(block_ids))
    block_ids, weights = block_ids[perm], weights[perm]
    order = np.argsort(-weights, kind="stable")

    totals = np.zeros(n_splits)
    counts = np.zeros(n_splits, dtype=int)
    block_fold: dict[int, int] = {}
    for i in order:
        # lightest fold; ties go to the fold with fewer blocks, then lowest index
        k = int(np.lexsort((np.arange(n_splits), counts, totals))[0])
        block_fold[int(block_ids[i])] = k
        totals[k] += weights[i]
        counts[k] += 1
    return block_fold


def make_fold_plan(
    labels: np.ndarray,
    table: pd.DataFrame,
    *,
    block_size_px: int,
    n_splits: int = 5,
    seed: int = 42,
) -> FoldPlan:
    """Assign packages to blocks (by centroid) and blocks to folds.

    ``labels`` and ``table`` come from ``fault_packages`` and ``package_table``.
    """
    if block_size_px < 1:
        raise ValueError("block_size_px must be >= 1")
    n_pkg = int(labels.max())
    if n_pkg != len(table):
        raise ValueError("labels and table do not match")

    plan_stub = FoldPlan(labels.shape, block_size_px, n_splits, None, None, {})
    pkg_ids = table["package"].to_numpy()
    blocks = plan_stub.block_of(table["centroid_row"], table["centroid_col"])

    package_block = np.full(n_pkg + 1, -1, dtype=np.int64)
    package_block[pkg_ids] = blocks

    block_weight = pd.Series(table["n_pixels"].to_numpy()).groupby(blocks).sum()
    if len(block_weight) < n_splits:
        raise ValueError(f"only {len(block_weight)} blocks with faults for {n_splits} folds")
    block_fold = _deal_blocks(
        block_weight.index.to_numpy(), block_weight.to_numpy(), n_splits, seed
    )

    package_fold = np.full(n_pkg + 1, -1, dtype=np.int64)
    package_fold[pkg_ids] = [block_fold[int(b)] for b in blocks]
    return FoldPlan(labels.shape, block_size_px, n_splits, package_block, package_fold, block_fold)


def pixel_folds(labels: np.ndarray, plan: FoldPlan) -> np.ndarray:
    """Fold that hides each fault pixel (via its package); -1 where no fault."""
    return plan.package_fold[labels]


def hidden_mask(labels: np.ndarray, plan: FoldPlan, k: int) -> np.ndarray:
    """Fault pixels hidden in fold ``k`` (whole packages, any block)."""
    return pixel_folds(labels, plan) == k


def training_target(labels: np.ndarray, plan: FoldPlan, k: int) -> np.ndarray:
    """Training labels for fold ``k`` (D3): visible faults = 1, everything else 0.

    The hidden packages are 0, like the unknown faults of the real exam.
    """
    folds = pixel_folds(labels, plan)
    return ((labels > 0) & (folds != k)).astype(np.uint8)


def fold_summary(labels: np.ndarray, plan: FoldPlan) -> pd.DataFrame:
    """Blocks, packages and fault pixels per fold."""
    rows = []
    folds = pixel_folds(labels, plan)
    total = int((labels > 0).sum())
    for k in range(plan.n_splits):
        n_px = int((folds == k).sum())
        rows.append(
            {
                "fold": k,
                "blocks": sum(1 for f in plan.block_fold.values() if f == k),
                "packages": int((plan.package_fold == k).sum()),
                "fault_pixels": n_px,
                "share": n_px / total,
            }
        )
    return pd.DataFrame(rows)


def crossing_shares(labels: np.ndarray, plan: FoldPlan) -> dict[str, float]:
    """How many fault pixels sit outside their package's block.

    other_block: pixel lies in a different block from its package's block.
    other_fold: that block belongs to another fold. This is the case that
        matters: there the hidden tail sits in a neighbourhood whose other
        faults are visible in the same fold.
    """
    rows, cols = np.nonzero(labels)
    pkg = labels[rows, cols]
    pix_block = plan.block_of(rows, cols)
    pkg_block = plan.package_block[pkg]
    other_block = pix_block != pkg_block
    # blocks without packages are not in block_fold: they belong to no fold
    pix_block_fold = np.array([plan.block_fold.get(int(b), -1) for b in pix_block])
    other_fold = other_block & (pix_block_fold != plan.package_fold[pkg])
    return {
        "other_block": float(other_block.mean()),
        "other_fold": float(other_fold.mean()),
    }


def package_nearest_distances(labels: np.ndarray, *, pixel_size_m: float = 100.0) -> np.ndarray:
    """Floor: for each package, the distance (m) to the nearest other package.

    Exact: querying ``n_p + 1`` neighbours for a package of ``n_p`` pixels
    guarantees at least one neighbour from another package.
    Returns an array indexed by package id (index 0 is NaN).
    """
    rows, cols = np.nonzero(labels)
    lab = labels[rows, cols]
    xy = np.column_stack([cols, rows]).astype(np.float64) * pixel_size_m
    tree = cKDTree(xy)
    n_pkg = int(labels.max())
    out = np.full(n_pkg + 1, np.nan)
    if n_pkg < 2:
        return out
    order = np.argsort(lab, kind="stable")
    starts = np.searchsorted(lab[order], np.arange(1, n_pkg + 2))
    for p in range(1, n_pkg + 1):
        idx_p = order[starts[p - 1] : starts[p]]
        k = min(len(idx_p) + 1, len(lab))
        dist, nn = tree.query(xy[idx_p], k=k)
        dist, nn = np.atleast_2d(dist), np.atleast_2d(nn)
        other = lab[nn] != p
        out[p] = np.where(other, dist, np.inf).min()
    return out


def hidden_to_visible_distances(
    labels: np.ndarray, plan: FoldPlan, *, pixel_size_m: float = 100.0
) -> np.ndarray:
    """CV distances: for each package, the distance (m) from the package to the
    nearest fault that is visible in the fold where the package is hidden.

    Returns an array indexed by package id (index 0 is NaN).
    """
    folds = pixel_folds(labels, plan)
    out = np.full(int(labels.max()) + 1, np.nan)
    for k in range(plan.n_splits):
        ids = np.nonzero(plan.package_fold == k)[0]
        if ids.size == 0:
            continue
        visible = (labels > 0) & (folds != k)
        dist = ndimage.distance_transform_edt(~visible, sampling=pixel_size_m)
        out[ids] = ndimage.minimum(dist, labels=labels, index=ids)
    return out


def ceiling_distances(
    fault_mask: np.ndarray, valid: np.ndarray, *, pixel_size_m: float = 100.0
) -> np.ndarray:
    """Ceiling: distance (m) from every valid non-fault pixel to the nearest
    known fault. This is the distance a new fault would have if it could be
    anywhere on the map."""
    dist = ndimage.distance_transform_edt(~fault_mask, sampling=pixel_size_m)
    return dist[valid & ~fault_mask]


def score_folds(
    preds: Sequence[np.ndarray],
    labels: np.ndarray,
    plan: FoldPlan,
    *,
    alpha: float = 0.2,
    beta: float = 0.8,
    radius_m: float = 300.0,
    pixel_size_m: float = 100.0,
) -> tuple[pd.DataFrame, float]:
    """Score one whole-map prediction per fold, like the real evaluator (D4).

    For fold k: truth = packages hidden in k, exclude = faults visible in k.
    Returns a per-fold table and the pooled DTI from the summed TP, FP and FN.
    NaN predictions (outside the area) count as 0.
    """
    from gems.metric import distance_weighted_tversky

    if len(preds) != plan.n_splits:
        raise ValueError(f"expected {plan.n_splits} predictions, got {len(preds)}")
    folds = pixel_folds(labels, plan)
    rows = []
    for k, pred in enumerate(preds):
        if pred.shape != labels.shape:
            raise ValueError(f"fold {k}: prediction shape {pred.shape}")
        truth = folds == k
        visible = (labels > 0) & ~truth
        r = distance_weighted_tversky(
            np.nan_to_num(pred.astype(np.float64), nan=0.0),
            truth,
            exclude=visible,
            alpha=alpha,
            beta=beta,
            radius_m=radius_m,
            pixel_size_m=pixel_size_m,
        )
        rows.append({"fold": k, "tp": r.tp, "fp": r.fp, "fn": r.fn, "dti": r.score})
    table = pd.DataFrame(rows)
    tp, fp, fn = table["tp"].sum(), table["fp"].sum(), table["fn"].sum()
    pooled = float(tp / (tp + alpha * fp + beta * fn + 1e-8))
    return table, pooled
