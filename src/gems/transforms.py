"""Output transformations and diagnostics, chosen with the practice exam
(never with the leaderboard).

The metric scores probabilities as they are, so the shape of the output
matters. Hypotheses to test in the CV, not decisions:

- "all or nothing": binary outputs (``top_fraction``) may beat soft ones;
- suppressing predictions near known faults (``suppress_near``) may help,
  because the real exam punishes painting near known faults (R02 vs R03).

Line width (thinning) comes later.

All functions take the fold's training target (visible faults = 1): in the
CV, "known faults" means the faults visible in that fold, never the hidden
ones. For a real submission, pass all known faults.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

__all__ = [
    "distance_to_known",
    "suppress_near",
    "top_fraction",
    "prior_correct",
    "mass_near_known",
]


def distance_to_known(target: np.ndarray, *, pixel_size_m: float = 100.0) -> np.ndarray:
    """Distance (m) from every pixel to the nearest known (target == 1) fault."""
    return ndimage.distance_transform_edt(target == 0, sampling=pixel_size_m)


def suppress_near(
    pred: np.ndarray,
    target: np.ndarray,
    d_m: float,
    *,
    pixel_size_m: float = 100.0,
    dist: np.ndarray | None = None,
) -> np.ndarray:
    """Set to 0 every prediction closer than ``d_m`` to a known fault.

    ``d_m = 0`` changes nothing (the known pixels themselves are excluded by
    the metric anyway). Pass a precomputed ``dist`` to avoid recomputing it.

    Caveat for the CV: by the package rule, no hidden fault is within 300 m of
    a visible one, so the CV cannot see the cost of suppressing that close.
    In the real exam some new faults are within 300 m of known ones (forum),
    so the CV is optimistic about small ``d_m``.
    """
    if dist is None:
        dist = distance_to_known(target, pixel_size_m=pixel_size_m)
    out = np.array(pred, dtype=np.float32, copy=True)
    out[(dist < d_m) & np.isfinite(out)] = 0.0
    return out


def top_fraction(
    pred: np.ndarray,
    valid: np.ndarray,
    frac: float,
    *,
    among: np.ndarray | None = None,
) -> np.ndarray:
    """Binary output: 1 on the highest predictions, 0 on the rest of the valid
    area, NaN outside it.

    The threshold is the ``1 - frac`` quantile over ``among`` (default: the
    valid area). Use ``among = valid & (target == 0)`` so that the known fault
    pixels, which the metric excludes, do not use up the budget.
    """
    if not 0 < frac <= 1:
        raise ValueError("frac must be in (0, 1]")
    pool = valid if among is None else (among & valid)
    v = pred[pool]
    thr = np.quantile(v[np.isfinite(v)], 1 - frac)
    p = np.nan_to_num(pred, nan=-np.inf)
    # pred > 0: if the threshold falls to 0 (many suppressed pixels), ">= thr"
    # alone would switch the suppressed pixels back on.
    out = ((p >= thr) & (p > 0)).astype(np.float32)
    out[~valid] = np.nan
    return out


def prior_correct(pred: np.ndarray, keep_rate: float) -> np.ndarray:
    """Undo the inflation caused by keeping only ``keep_rate`` of the negatives
    when training: odds are multiplied by ``keep_rate``.

    With 10 negatives per positive, raw probabilities are roughly 10x too high
    in odds. The corrected values are still not calibrated for unlabeled
    positives (PU), but their scale is closer to the truth.
    """
    p = np.clip(np.asarray(pred, dtype=np.float64), 0.0, 1.0)
    odds = p / np.clip(1.0 - p, 1e-12, None) * keep_rate
    return (odds / (1.0 + odds)).astype(np.float32)


def mass_near_known(
    pred: np.ndarray,
    target: np.ndarray,
    valid: np.ndarray,
    d_m: float = 1000.0,
    *,
    pixel_size_m: float = 100.0,
    dist: np.ndarray | None = None,
) -> dict[str, float]:
    """How much of the predicted mass sits within ``d_m`` of known faults.

    Compared with the share of area there (what a map unrelated to the known
    faults would give). Known fault pixels themselves are left out.
    """
    if dist is None:
        dist = distance_to_known(target, pixel_size_m=pixel_size_m)
    pool = valid & (target == 0) & np.isfinite(pred)
    near = dist < d_m
    p = np.clip(pred[pool], 0.0, None)
    total = p.sum()
    return {
        "mass_share": float(p[near[pool]].sum() / total) if total > 0 else np.nan,
        "area_share": float(near[pool].mean()),
    }
