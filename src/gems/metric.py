"""Distance-weighted Tversky index (DTI) used to score the GEMS Prize Challenge.

Implemented from the formulas on the challenge's problem-description page:

    k(d)  = max(1 - d / R, 0)                      triangular kernel, R = 300 m
    TP_w  = sum_{g in G} max_{x: d(x,g) <= R} p(x) k(d(x, g))
    FP_w  = sum_{x: p(x) > 0} p(x) [1 - max_{g in G} k(d(x, g))]
    FN_w  = sum_{g in G} [1 - max_{x: d(x,g) <= R} p(x) k(d(x, g))]
    DTI   = TP_w / (TP_w + alpha FP_w + beta FN_w + eps),  alpha = 0.2, beta = 0.8

This is our own reimplementation, not the official scoring code. Until it
reproduces the worked example on the challenge page (DTI = 0.60), treat its
output as an approximation of the leaderboard score.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DTIResult:
    """Components and value of the distance-weighted Tversky index."""

    tp: float
    fp: float
    fn: float
    score: float


def _kernel_offsets(radius_m: float, pixel_size_m: float) -> list[tuple[int, int, float]]:
    """Pixel offsets (drow, dcol, weight) with a positive triangular-kernel weight."""
    r_px = int(np.floor(radius_m / pixel_size_m))
    offsets = []
    for dr in range(-r_px, r_px + 1):
        for dc in range(-r_px, r_px + 1):
            d = np.hypot(dr, dc) * pixel_size_m
            w = max(1.0 - d / radius_m, 0.0)
            if w > 0:
                offsets.append((dr, dc, w))
    return offsets


def _shift(arr: np.ndarray, dr: int, dc: int) -> np.ndarray:
    """Return out with out[i, j] = arr[i + dr, j + dc], zero-padded at the edges."""
    out = np.zeros_like(arr)
    h, w = arr.shape
    src_r = slice(max(dr, 0), h + min(dr, 0))
    src_c = slice(max(dc, 0), w + min(dc, 0))
    dst_r = slice(max(-dr, 0), h + min(-dr, 0))
    dst_c = slice(max(-dc, 0), w + min(-dc, 0))
    out[dst_r, dst_c] = arr[src_r, src_c]
    return out


def kernel_weighted_max(arr: np.ndarray, radius_m: float, pixel_size_m: float) -> np.ndarray:
    """For every pixel, the maximum of arr(x) * k(d) over neighbours x within radius_m."""
    out = np.zeros_like(arr, dtype=np.float64)
    for dr, dc, w in _kernel_offsets(radius_m, pixel_size_m):
        np.maximum(out, _shift(arr, dr, dc) * w, out=out)
    return out


def distance_weighted_tversky(
    pred: np.ndarray,
    truth: np.ndarray,
    *,
    alpha: float = 0.2,
    beta: float = 0.8,
    radius_m: float = 300.0,
    pixel_size_m: float = 100.0,
    eps: float = 1e-8,
) -> DTIResult:
    """Compute the distance-weighted Tversky index between two 2-D rasters.

    Args:
        pred: Fault probabilities in [0, 1]. NaN (outside the study area) counts as 0.
        truth: Ground truth, 1 = fault pixel. NaN counts as 0.
        alpha: Weight of the false-positive term.
        beta: Weight of the false-negative term.
        radius_m: Support of the triangular kernel, in metres.
        pixel_size_m: Pixel size, in metres (square pixels assumed).
        eps: Small constant that avoids division by zero.

    Returns:
        DTIResult with the weighted TP, FP and FN counts and the score.
    """
    if pred.shape != truth.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} vs truth {truth.shape}")
    p = np.nan_to_num(pred.astype(np.float64), nan=0.0)
    if p.min() < 0 or p.max() > 1:
        raise ValueError("Predictions must be in [0, 1]")
    g = np.nan_to_num(truth.astype(np.float64), nan=0.0) > 0.5

    # Best kernel-weighted prediction near each ground-truth pixel
    best_pred_near = kernel_weighted_max(p, radius_m, pixel_size_m)
    tp = float(best_pred_near[g].sum())
    fn = float((1.0 - best_pred_near[g]).sum())

    # Closeness of each predicted pixel to the nearest ground-truth pixel
    closeness = kernel_weighted_max(g.astype(np.float64), radius_m, pixel_size_m)
    positive = p > 0
    fp = float((p[positive] * (1.0 - closeness[positive])).sum())

    score = tp / (tp + alpha * fp + beta * fn + eps)
    return DTIResult(tp=tp, fp=fp, fn=fn, score=score)
