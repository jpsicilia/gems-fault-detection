"""The frozen post-processing recipe (decision of 2026-11-10).

1. Suppress: set to 0 every prediction closer than ``d_m`` to a known fault.
2. Budget: the number of pixels a plain top-``frac`` would light among the
   scored non-known pixels.
3. Spacing: spend that budget greedily (highest first) on pixels at least
   ``r_m`` apart.

In the CV, "known faults" are the faults visible in the fold (its training
target). For a submission they are all known faults, and ``scored`` should be
the pixels the evaluator scores (features exist and the reference is not NaN).
"""

from __future__ import annotations

import numpy as np

from gems.spacing import indices_to_map, spaced_order
from gems.transforms import distance_to_known, suppress_near, top_fraction

__all__ = ["D_M", "R_M", "FRAC", "apply_recipe"]

D_M = 1000.0
R_M = 300.0
FRAC = 0.01


def apply_recipe(
    pred: np.ndarray,
    known: np.ndarray,
    valid: np.ndarray,
    *,
    scored: np.ndarray | None = None,
    d_m: float = D_M,
    r_m: float = R_M,
    frac: float = FRAC,
    pixel_size_m: float = 100.0,
    dist: np.ndarray | None = None,
    exempt: np.ndarray | None = None,
) -> np.ndarray:
    """Binary map (1 lit, 0 off, NaN outside ``valid``) from a probability map.

    ``known`` is 1 on known faults. ``scored`` restricts the budget and the
    selection (default: ``valid``). Pass ``dist`` (distance to known faults)
    to avoid recomputing it. ``exempt`` marks pixels the suppression leaves
    alone (e.g. ``gems.tips.end_exemption``: where a continuation would be).
    """
    known_mask = np.asarray(known) > 0
    if dist is None:
        dist = distance_to_known(known_mask.astype(np.uint8), pixel_size_m=pixel_size_m)
    s = suppress_near(pred, known_mask.astype(np.uint8), d_m, dist=dist)
    if exempt is not None:
        keep = np.asarray(exempt, dtype=bool) & ~known_mask
        s = np.where(keep, np.asarray(pred, dtype=np.float32), s)
    pool = valid if scored is None else (valid & scored)
    among = pool & ~known_mask
    plain = top_fraction(s, valid, frac, among=among)
    budget = int(np.nansum(plain[among]))
    idx = spaced_order(s, among, budget, r_m / pixel_size_m)
    return indices_to_map(idx, valid.shape, valid)
