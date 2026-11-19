"""Check the Earth Engine v7b test export against the local computation.

Recomputes ``gems.terrain.fine_features`` from the 10 m DEM of the v5a test (window +
5 km halo), averages to 20 m with ``block_mean`` and compares with the Earth Engine
export of the same window. The halo (5 km) is wider than the largest kernel radius
(relief200: 4 sigma = 800 m), so the window is free of edge effects.

Inputs:
  data/external/terrain_v5a/test/export_meta.json            (window position)
  data/external/terrain_v5a/test/terrain_v5a_test_dem10m.tif (10 m DEM, from the v5a test)
  data/external/terrain_v7b/test/terrain_v7b_test_20m*.tif   (this export)

PASS when every band has Pearson r >= 0.999 and fewer than 0.1 % of its pixels sit at
the int16 limits (a sign that the scale in FINE_INT16_SCALE is too large).
Usage: python scripts/check_terrain_v7b_test.py   (from the repo root)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gems.terrain import (  # noqa: E402
    FINE_BANDS,
    FINE_INT16_SCALE,
    NODATA_INT16,
    block_mean,
    fine_features,
)

V5A = Path("data/external/terrain_v5a/test")
V7B = Path("data/external/terrain_v7b/test")
REFERENCE = Path("data/raw/example_submission.tiff")
R_MIN, CLIP_MAX = 0.999, 1e-3


def main():
    meta = json.loads((V5A / "export_meta.json").read_text())
    (r, c), n, halo = meta["window_rc"], int(meta["window_cells"]), int(meta["halo_cells"])
    with rasterio.open(REFERENCE) as s:
        ref = s.transform
    k = 5  # 20 m pixels per 100 m cell

    with rasterio.open(V5A / "terrain_v5a_test_dem10m.tif") as s:
        dem = s.read(1, masked=True).astype(np.float64).filled(np.nan)
        t_dem = s.transform
    want = (ref.c + (c - halo) * 100.0, ref.f - (r - halo) * 100.0)
    assert abs(t_dem.c - want[0]) < 1e-6 and abs(t_dem.f - want[1]) < 1e-6, "DEM is off the grid"
    assert dem.shape == ((n + 2 * halo) * 10,) * 2, dem.shape
    print(
        f"local: fine_features on a {dem.shape[0]} x {dem.shape[1]} DEM of 10 m "
        f"(NaN {np.isnan(dem).mean():.2%}; NaN spreads through the kernels and is left out) ..."
    )
    f = fine_features(dem, pixel_size_m=10.0)
    a, b = halo * k, (halo + n) * k
    local = {name: block_mean(f[name], 2)[a:b, a:b] for name in FINE_BANDS}

    pieces = sorted(V7B.glob("terrain_v7b_test_20m*.tif"))
    assert len(pieces) == 1, f"expected one test file in {V7B}, found {pieces}"
    with rasterio.open(pieces[0]) as s:
        assert s.count == len(FINE_BANDS) and s.dtypes[0] == "int16", (s.count, s.dtypes)
        t = s.transform
        raw = s.read()
    assert abs(t.a - 20.0) < 1e-9 and abs(t.e + 20.0) < 1e-9, t
    assert abs(t.c - (ref.c + c * 100.0)) < 1e-6 and abs(t.f - (ref.f - r * 100.0)) < 1e-6, t
    assert raw.shape[1:] == (n * k, n * k), raw.shape

    ok = True
    print(
        f"\n{'band':<10} {'r':>8} {'median |diff|':>14} {'p99 |diff|':>11} {'at int16 limit':>15}"
    )
    for i, name in enumerate(FINE_BANDS):
        q = raw[i]
        bad = q == NODATA_INT16
        clipped = float((np.abs(q[~bad].astype(np.int32)) >= 32767).mean())
        ee_val = q.astype(np.float64) / FINE_INT16_SCALE[name]
        m = ~bad & np.isfinite(local[name])
        d = np.abs(ee_val[m] - local[name][m])
        rr = float(np.corrcoef(ee_val[m], local[name][m])[0, 1])
        good = rr >= R_MIN and clipped < CLIP_MAX and bad.mean() < 1e-3
        ok &= good
        print(
            f"{name:<10} {rr:8.5f} {np.median(d):14.3g} {np.quantile(d, 0.99):11.3g} "
            f"{clipped:15.4%}  {'ok' if good else 'FAIL'}"
        )
    print(f"\nnodata pixels in the window: {float((raw == NODATA_INT16).mean()):.4%}")

    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(2, len(FINE_BANDS), figsize=(4 * len(FINE_BANDS), 8))
        for i, name in enumerate(FINE_BANDS):
            e = raw[i].astype(np.float64) / FINE_INT16_SCALE[name]
            lo, hi = np.nanquantile(local[name], [0.02, 0.98])
            ax[0, i].imshow(e[:400, :400], vmin=lo, vmax=hi, cmap="gray")
            ax[1, i].imshow(local[name][:400, :400], vmin=lo, vmax=hi, cmap="gray")
            ax[0, i].set_title(f"{name} · Earth Engine")
            ax[1, i].set_title(f"{name} · local")
        for x in ax.ravel():
            x.set_axis_off()
        fig.tight_layout()
        fig.savefig(V7B / "check.png", dpi=80)
        print(f"figure -> {V7B / 'check.png'} (top-left 8 x 8 km of the window)")
    except ImportError:
        pass

    print("\nPASS" if ok else "\nFAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
