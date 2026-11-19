"""Cross-fitting groups for models that see every pixel (the U-Net, v7).

Why: in the CV the hidden packages are 0 in training, like the unknown faults
of the real exam. LightGBM saw ~12 % of those pixels and cannot memorise them
(leaves of >= 200 pixels). A U-Net learns from every pixel and has the capacity
to memorise "nothing here" exactly where the new faults are. Cross-fitting
avoids it: the map is cut into groups of blocks, one model per group is trained
on the other groups, and each group is predicted by the model that never saw
it (PU learning: no pixel is scored by a model that was told it is a 0).

The groups are aligned with the CV: a block that holds packages keeps its fold
as its group, so in fold k the packages hidden in k lie in group k (except the
tails that cross into another block). The blocks without packages, which the CV
does not deal, are dealt to the groups by valid area, heaviest first, to the
lightest group, so every model trains on about the same area.
"""

from __future__ import annotations

import numpy as np

from gems.folds import FoldPlan

__all__ = ["crossfit_groups"]


def crossfit_groups(plan: FoldPlan, valid: np.ndarray, *, seed: int = 0) -> np.ndarray:
    """Group (0 .. n_splits - 1) of every pixel; -1 outside ``valid``.

    Uses the same square blocks as ``plan``. Ties between blocks of equal area
    are broken at random with ``seed`` (reproducible).
    """
    h, w = valid.shape
    if (h, w) != tuple(plan.shape):
        raise ValueError(f"valid has shape {valid.shape}, the plan {plan.shape}")
    b = plan.block_size_px
    nbc = int(np.ceil(w / b))
    rows = (np.arange(h) // b)[:, None]
    cols = (np.arange(w) // b)[None, :]
    block = rows * nbc + cols
    n_blocks = int(np.ceil(h / b)) * nbc
    area = np.bincount(block[valid], minlength=n_blocks).astype(np.float64)

    group_of = np.full(n_blocks, -1, dtype=np.int64)
    totals = np.zeros(plan.n_splits)
    counts = np.zeros(plan.n_splits, dtype=int)
    for blk, f in plan.block_fold.items():
        group_of[blk] = f
        totals[f] += area[blk]
        counts[f] += 1

    free = np.flatnonzero((group_of < 0) & (area > 0))
    free = free[np.random.default_rng(seed).permutation(free.size)]
    for blk in free[np.argsort(-area[free], kind="stable")]:
        g = int(np.lexsort((np.arange(plan.n_splits), counts, totals))[0])
        group_of[blk] = g
        totals[g] += area[blk]
        counts[g] += 1

    out = group_of[block].astype(np.int8)
    out[~valid] = -1
    return out
