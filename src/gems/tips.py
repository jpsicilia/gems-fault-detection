"""Fault tips and end-aware suppression: the CV's blind spot for continuations.

The forum defines a new fault as any fault pixel not already in USGS/INGENIOUS,
including continuations beyond a known fault's end, splays and parallel
strands. The main CV hides whole packages, so it never hides only the end of a
fault that stays visible, and it cannot measure what the 1000 m suppression
costs on continuations.

- ``package_axes``: centroid, main direction (PCA) and extent along it per package.
- ``tip_mask``: the last ``tip_m`` metres at both ends of every package at least
  ``min_len_m`` long (measured along its main direction).
- ``end_exemption``: pixels within ``d_m`` of a known fault whose nearest known
  pixel lies in the end zone of its fault and that sit inside a cone around the
  fault's outward direction. Suppression leaves them alone (they are where a
  continuation would be), and still applies on the sides of the fault.

Faults are approximated by a straight main direction; for curved or branched
faults the tips and ends are approximate.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from gems.packages import fault_packages

__all__ = ["package_axes", "tip_mask", "end_exemption"]


def package_axes(labels: np.ndarray, *, pixel_size_m: float = 100.0):
    """Per package id (index 0 unused): centroid (row, col), unit axis (dc, dr),
    and min / max position along the axis in metres. Also returns, per pixel of
    a package, its position along its package's axis (metres; NaN elsewhere).
    """
    labels = np.asarray(labels)
    n = int(labels.max()) + 1
    r, c = np.nonzero(labels > 0)
    lab = labels[r, c]
    cnt = np.bincount(lab, minlength=n).astype(np.float64)
    safe = np.maximum(cnt, 1.0)
    mr = np.bincount(lab, weights=r, minlength=n) / safe
    mc = np.bincount(lab, weights=c, minlength=n) / safe
    dr, dc = r - mr[lab], c - mc[lab]
    srr = np.bincount(lab, weights=dr * dr, minlength=n) / safe
    scc = np.bincount(lab, weights=dc * dc, minlength=n) / safe
    src = np.bincount(lab, weights=dr * dc, minlength=n) / safe
    theta = 0.5 * np.arctan2(2.0 * src, scc - srr)  # angle of the main axis in (col, row)
    ax_c, ax_r = np.cos(theta), np.sin(theta)
    t = (dc * ax_c[lab] + dr * ax_r[lab]) * pixel_size_m
    tmin = np.full(n, np.inf)
    tmax = np.full(n, -np.inf)
    np.minimum.at(tmin, lab, t)
    np.maximum.at(tmax, lab, t)
    t_map = np.full(labels.shape, np.nan)
    t_map[r, c] = t
    return {
        "centroid": (mr, mc),
        "axis": (ax_c, ax_r),
        "tmin": tmin,
        "tmax": tmax,
        "t": t_map,
        "count": cnt,
    }


def tip_mask(
    labels: np.ndarray,
    *,
    tip_m: float = 2000.0,
    min_len_m: float = 6000.0,
    pixel_size_m: float = 100.0,
) -> np.ndarray:
    """Pixels in the last ``tip_m`` metres at either end of packages >= ``min_len_m`` long."""
    ax = package_axes(labels, pixel_size_m=pixel_size_m)
    length = ax["tmax"] - ax["tmin"]
    long_pkg = np.isfinite(length) & (length >= min_len_m)
    lab = np.asarray(labels)
    t = ax["t"]
    on = lab > 0
    out = np.zeros(lab.shape, dtype=bool)
    li = lab[on]
    ti = t[on]
    out[on] = long_pkg[li] & ((ti - ax["tmin"][li] <= tip_m) | (ax["tmax"][li] - ti <= tip_m))
    return out


def end_exemption(
    known: np.ndarray,
    *,
    d_m: float = 1000.0,
    end_zone_m: float = 200.0,
    cone_deg: float = 30.0,
    min_len_m: float = 1000.0,
    merge_dist_m: float = 300.0,
    pixel_size_m: float = 100.0,
) -> np.ndarray:
    """Pixels near a known fault that lie beyond one of its ends, along its direction.

    A pixel p (0 < distance < ``d_m``) is exempt when its nearest known pixel q
    is within ``end_zone_m`` of an end of q's fault (faults grouped like the
    packages, ``merge_dist_m``; only faults >= ``min_len_m`` long) and the
    direction q -> p is within ``cone_deg`` of that end's outward direction.
    """
    known = np.asarray(known) > 0
    out = np.zeros(known.shape, dtype=bool)
    if not known.any():
        return out
    labels = fault_packages(
        known.astype(np.uint8), merge_dist_m=merge_dist_m, pixel_size_m=pixel_size_m
    )
    ax = package_axes(labels, pixel_size_m=pixel_size_m)
    length = ax["tmax"] - ax["tmin"]
    ok = np.isfinite(length) & (length >= min_len_m)
    ax_c, ax_r = ax["axis"]

    # outward direction at the ends of each fault (0 elsewhere)
    dir_c = np.zeros(known.shape)
    dir_r = np.zeros(known.shape)
    r, c = np.nonzero(known)
    li = labels[r, c]
    t = ax["t"][r, c]
    at_max = ok[li] & (ax["tmax"][li] - t <= end_zone_m)
    at_min = ok[li] & (t - ax["tmin"][li] <= end_zone_m) & ~at_max
    sign = np.where(at_max, 1.0, np.where(at_min, -1.0, 0.0))
    dir_c[r, c] = sign * ax_c[li]
    dir_r[r, c] = sign * ax_r[li]

    dist, (ir, ic) = ndimage.distance_transform_edt(
        ~known, sampling=pixel_size_m, return_indices=True
    )
    near = (dist > 0) & (dist < d_m)
    pr, pc = np.nonzero(near)
    qr, qc = ir[pr, pc], ic[pr, pc]
    vc, vr = (pc - qc).astype(np.float64), (pr - qr).astype(np.float64)
    norm = np.hypot(vc, vr)
    cos = (vc * dir_c[qr, qc] + vr * dir_r[qr, qc]) / norm
    out[pr, pc] = cos >= np.cos(np.radians(cone_deg))
    return out
