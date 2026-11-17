"""Check the Earth Engine test export against the local computation on the same DEM.

Reads data/external/terrain_v5a/test/: the 100 m features Earth Engine computed for
the test window and the 10 m DEM it used (+ halo). Recomputes the features locally
with ``gems.terrain`` and compares band by band. A wrong projection or scale in
Earth Engine (degrees instead of metres, 100 m instead of 10 m) shows up as a
large ratio or a low correlation.

Pass: every band has correlation >= 0.99 and median |EE / local - 1| < 2 %.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gems.terrain import block_summaries, terrain_features  # noqa: E402

D = Path("data/external/terrain_v5a/test")
meta = json.loads((D / "export_meta.json").read_text())
names, scales = meta["bands"], meta["scales_m"]
W, halo = meta["window_cells"], meta["halo_cells"]


def read_one(prefix):
    files = sorted(D.glob(f"{prefix}*.tif"))
    assert len(files) == 1, f"expected one {prefix}*.tif in {D}, found {files}"
    with rasterio.open(files[0]) as s:
        assert s.crs.to_epsg() == 32611, s.crs
        return s.read(masked=True).astype("float64").filled(np.nan), s.transform


ee100, t100 = read_one("terrain_v5a_test_100m")
dem, t10 = read_one("terrain_v5a_test_dem10m")
dem = dem[0]
print(
    f"EE features {ee100.shape}, pixel {t100.a} m | DEM {dem.shape}, pixel {t10.a} m, "
    f"elevation {np.nanmin(dem):.0f}-{np.nanmax(dem):.0f} m, NaN {np.isnan(dem).mean():.2%}"
)
assert abs(t10.a - 10) < 1e-6 and abs(t100.a - 100) < 1e-6
# the DEM starts `halo` cells (x 10 subpixels) before the window, on the same grid
assert abs((t100.c - t10.c) - halo * 100) < 1e-6 and abs((t10.f - t100.f) - halo * 100) < 1e-6, (
    t10,
    t100,
)

feats = terrain_features(dem, scales, pixel_size_m=10.0)
k = 10
inner = slice(halo * k, (halo + W) * k)
rows = []
for L in scales:
    for kind in ("slope", "coh", "curv"):
        s = block_summaries(feats[f"{kind}{L}"][inner, inner], k)
        for stat in ("max", "p90", "stdDev"):
            name = f"{kind}{L}_{stat}"
            a, b = ee100[names.index(name)][:W, :W].ravel(), s[stat].ravel()
            ok = np.isfinite(a) & np.isfinite(b)
            r = np.corrcoef(a[ok], b[ok])[0, 1]
            rel = np.median(np.abs(a[ok] / (b[ok] + 1e-30) - 1))
            rows.append((name, r, rel, np.median(a[ok]), np.median(b[ok])))
print(f"\n{'band':<16} {'corr':>7} {'med |EE/local-1|':>17} {'median EE':>11} {'median local':>13}")
for name, r, rel, ma, mb in rows:
    print(f"{name:<16} {r:7.4f} {rel:17.2%} {ma:11.4g} {mb:13.4g}")
bad = [n for n, r, rel, _, _ in rows if not (r >= 0.99 and rel < 0.02)]
print(
    "\nPASS: Earth Engine matches the local computation"
    if not bad
    else f"\nFAIL on {len(bad)} bands: {bad}"
)
