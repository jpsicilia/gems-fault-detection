"""Run a model through the practice exam (validation step 3 onwards).

A *model* here is any function ``model(target, k) -> prediction``:

- ``target`` is the training map of fold ``k`` (``training_target``): visible
  faults are 1, everything else (including the hidden packages) is 0.
- the prediction is a 2-D probability map of the whole raster.

``run_practice`` trains one model per fold, lets it predict the whole map and
scores it like the real evaluator (``score_folds``). The same function will
run the dummy model, LightGBM and anything that comes later.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from gems.folds import FoldPlan, score_folds, training_target

__all__ = ["load_plan", "run_practice"]

Model = Callable[[np.ndarray, int], np.ndarray]


def load_plan(path: str | Path) -> tuple[np.ndarray, np.ndarray, FoldPlan]:
    """Load a fold plan saved by notebook 05: ``(labels, valid, plan)``."""
    with np.load(path) as z:
        labels = z["labels"]
        valid = z["valid"]
        package_fold = z["package_fold"]
        package_block = z["package_block"]
        block_size_px = int(z["block_size_px"])
        n_splits = int(z["n_splits"])
    # Blocks that hold packages are exactly the blocks that were dealt.
    has_pkg = package_block >= 0
    block_fold = {
        int(b): int(f) for b, f in zip(package_block[has_pkg], package_fold[has_pkg], strict=True)
    }
    plan = FoldPlan(labels.shape, block_size_px, n_splits, package_block, package_fold, block_fold)
    return labels, valid, plan


def run_practice(
    model: Model,
    labels: np.ndarray,
    plan: FoldPlan,
    *,
    valid: np.ndarray | None = None,
    pixel_size_m: float = 100.0,
) -> tuple[pd.DataFrame, float]:
    """Train and score ``model`` on every fold of ``plan``.

    Predictions outside ``valid`` are set to NaN (they cannot be submitted).
    Returns the per-fold table and the pooled DTI.
    """
    preds = []
    for k in range(plan.n_splits):
        target = training_target(labels, plan, k)
        pred = np.asarray(model(target, k), dtype=np.float32)
        if pred.shape != labels.shape:
            raise ValueError(f"fold {k}: model returned shape {pred.shape}")
        if valid is not None:
            pred = np.where(valid, pred, np.nan).astype(np.float32)
        preds.append(pred)
    return score_folds(preds, labels, plan, pixel_size_m=pixel_size_m)
