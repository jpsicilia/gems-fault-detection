"""Spaced selection ("dispersion") for binary outputs.

The metric credits every truth pixel within 300 m of a lit pixel (the truth
side takes the best nearby prediction), so lit pixels packed together waste
budget: the second pixel next to the first adds FP but little TP. Spaced
selection spends the same budget on pixels at least ``r`` apart.

Algorithm (greedy non-maximum suppression):
order candidates by score, highest first; accept a pixel only if no pixel
accepted before is closer than ``r``; stop when ``n`` pixels are accepted or
the candidates run out.

The accepted list is returned in acceptance order, so the selection for a
smaller budget is a prefix of the selection for a larger one: one pass serves
every budget.
"""

from __future__ import annotations

import numpy as np

__all__ = ["spaced_order", "indices_to_map"]


def _disk_offsets(r_px: float, width: int) -> list[int]:
    """Flat offsets of all cells strictly closer than ``r_px`` to the centre."""
    R = int(np.ceil(r_px))
    offs = []
    for di in range(-R, R + 1):
        for dj in range(-R, R + 1):
            if di * di + dj * dj < r_px * r_px:
                offs.append(di * width + dj)
    return offs


def spaced_order(
    score: np.ndarray,
    among: np.ndarray,
    n: int,
    r_px: float,
    *,
    chunk: int = 200_000,
) -> np.ndarray:
    """Greedy spaced selection of up to ``n`` pixels of ``among`` by ``score``.

    Only pixels with a finite score above 0 are candidates (suppressed pixels
    stay off). ``r_px = 0`` gives a plain top-n. Returns flat indices into
    ``score.ravel()`` in acceptance order.
    """
    h, w = score.shape
    flat = score.ravel()
    cand = np.flatnonzero(among.ravel() & np.isfinite(flat) & (flat > 0))
    order = cand[np.argsort(-flat[cand], kind="stable")]
    if r_px <= 0 or n <= 0:
        return order[: max(n, 0)]

    R = int(np.ceil(r_px))
    w2 = w + 2 * R
    blocked = bytearray((h + 2 * R) * w2)  # padded, so offsets never wrap
    offs = _disk_offsets(r_px, w2)
    accepted: list[int] = []
    for a in range(0, order.size, chunk):
        block = order[a : a + chunk]
        rows, cols = np.divmod(block, w)
        padded = ((rows + R) * w2 + (cols + R)).tolist()
        for orig, idx in zip(block.tolist(), padded, strict=True):
            if blocked[idx]:
                continue
            accepted.append(orig)
            if len(accepted) >= n:
                return np.asarray(accepted, dtype=np.int64)
            for o in offs:
                blocked[idx + o] = 1
    return np.asarray(accepted, dtype=np.int64)


def indices_to_map(idx: np.ndarray, shape: tuple[int, int], valid: np.ndarray) -> np.ndarray:
    """Binary map: 1 on ``idx``, 0 on the rest of ``valid``, NaN outside."""
    out = np.zeros(shape[0] * shape[1], dtype=np.float32)
    out[idx] = 1.0
    out = out.reshape(shape)
    out[~valid] = np.nan
    return out
