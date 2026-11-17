"""Export the v5a terrain features from Earth Engine on the competition grid.

Source: USGS 3DEP 10 m (Earth Engine "USGS/3DEP/10m_collection"), public domain.

Pipeline (all server-side):
  1. each 3DEP image -> bilinear resampling; mosaic; reproject to EPSG:32611 on a
     10 m grid nested in the reference 100 m grid (same origin, 10 x 10 subpixels
     per cell). The projection is fixed here, before any convolution.
  2. per scale L in 30 / 100 / 300 m: Gaussian-derivative kernels built by
     ``gems.terrain.gauss_kernels`` (sigma_d = L / 2, rho = L), applied as separable
     fixed kernels -> slope, structure-tensor coherence, |largest Hessian eigenvalue|.
  3. reduceResolution to the reference 100 m grid: max, p90, stdDev of the 100
     subpixels -> 27 bands, in the order of ``gems.terrain.terrain_band_names``.

The export covers the whole reference rectangle; Earth Engine fetches the
neighbours outside each block itself, so no feature sees an edge inside the
valid area.

Usage (from the repo root, after ``pip install earthengine-api``):
  python scripts/export_terrain_v5a.py --project <ee-project> --mode test
  python scripts/export_terrain_v5a.py --project <ee-project> --mode full --strips 4

``test`` exports a 25.6 km window rich in known faults (features at 100 m) and the
10 m DEM Earth Engine used around it (+5 km), for ``scripts/check_terrain_test.py``.
Outputs go to Google Drive (folder ``--folder``); download them to
data/external/terrain_v5a/<mode>/. A metadata file is written there now.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gems.terrain import gauss_kernels, terrain_band_names  # noqa: E402

DATASET = "USGS/3DEP/10m_collection"
SCALES_M = (30, 100, 300)
REFERENCE = Path("data/raw/example_submission.tiff")
FEATURES = Path("data/raw/gems-geodawn-numerical-features.tiff")
FAULTS = Path("data/raw/existing_faults.tiff")
OUT = Path("data/external/terrain_v5a")
FINE, COARSE = 10.0, 100.0
WINDOW, HALO = (
    256,
    50,
)  # test window in 100 m cells, halo of the 10 m DEM in 100 m cells


def ee_kernels(ee, sigma_px):
    """Row (1 x n) and column (n x 1) fixed kernels for g, dg, d2g."""
    out = {}
    for name, w in zip(("g", "dg", "d2g"), gauss_kernels(sigma_px), strict=True):
        n, c = len(w), len(w) // 2
        w = [float(v) for v in w]
        out[name] = (
            ee.Kernel.fixed(n, 1, [w], c, 0, False),
            ee.Kernel.fixed(1, n, [[v] for v in w], 0, c, False),
        )
    return out


def terrain_image(ee, dem10):
    bands = []
    for L in SCALES_M:
        k = ee_kernels(ee, L / 2.0 / FINE)

        def sep(img, kx, ky, k=k):
            return img.convolve(k[kx][0]).convolve(k[ky][1])

        gx, gy = sep(dem10, "dg", "g"), sep(dem10, "g", "dg")
        hxx, hyy, hxy = (
            sep(dem10, "d2g", "g"),
            sep(dem10, "g", "d2g"),
            sep(dem10, "dg", "dg"),
        )
        slope = gx.hypot(gy).divide(FINE).atan().multiply(180.0 / math.pi)

        r = ee_kernels(ee, L / FINE)

        def smooth(img, r=r):
            return img.convolve(r["g"][0]).convolve(r["g"][1])

        jxx, jyy, jxy = (
            smooth(gx.multiply(gx)),
            smooth(gy.multiply(gy)),
            smooth(gx.multiply(gy)),
        )
        root = jxx.subtract(jyy).pow(2).add(jxy.pow(2).multiply(4)).sqrt()
        coh = root.divide(jxx.add(jyy).add(1e-12)).pow(2)

        half = hxx.add(hyy).multiply(0.5)
        rad = hxx.subtract(hyy).pow(2).multiply(0.25).add(hxy.pow(2)).sqrt()
        curv = half.add(rad).abs().max(half.subtract(rad).abs()).divide(FINE**2)
        bands += [
            slope.rename(f"slope{L}"),
            coh.rename(f"coh{L}"),
            curv.rename(f"curv{L}"),
        ]
    return ee.Image.cat(bands)


def rect(ee, x0, y_top, r0, r1, c0, c1, px):
    """Rectangle of grid rows [r0, r1) and cols [c0, c1), inset 1 m (exact pixel set)."""
    return ee.Geometry.Rectangle(
        [x0 + c0 * px + 1, y_top - r1 * px + 1, x0 + c1 * px - 1, y_top - r0 * px - 1],
        "EPSG:32611",
        False,
    )


def fault_window(shape):
    """Top-left cell of the WINDOW x WINDOW block with most known fault pixels in the valid area."""
    with rasterio.open(FAULTS) as s:
        faults = np.nan_to_num(s.read(1).astype("float32")) > 0.5
    with rasterio.open(FEATURES) as s:
        b1 = s.read(1, masked=True)
    valid = ~np.ma.getmaskarray(b1) & np.isfinite(b1.filled(np.nan))
    best, where = -1, None
    for r in range(HALO, shape[0] - WINDOW - HALO, WINDOW // 4):
        for c in range(HALO, shape[1] - WINDOW - HALO, WINDOW // 4):
            v = valid[r : r + WINDOW, c : c + WINDOW]
            if v.mean() < 0.9:
                continue
            n = int((faults[r : r + WINDOW, c : c + WINDOW] & v).sum())
            if n > best:
                best, where = n, (r, c)
    return where, best


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--project", required=True, help="Earth Engine cloud project id")
    ap.add_argument("--mode", choices=("test", "full"), required=True)
    ap.add_argument("--strips", type=int, default=4, help="full mode: number of horizontal strips")
    ap.add_argument("--folder", default="gems_terrain_v5a", help="Google Drive folder")
    args = ap.parse_args()

    import ee

    try:
        ee.Initialize(project=args.project)
    except Exception:
        ee.Authenticate()  # opens the browser once; credentials stay in ~/.config/earthengine
        ee.Initialize(project=args.project)

    with rasterio.open(REFERENCE) as s:
        assert s.crs.to_epsg() == 32611, s.crs
        t, H, W = s.transform, s.height, s.width
    assert abs(t.a - COARSE) < 1e-9 and abs(t.e + COARSE) < 1e-9 and t.b == 0 and t.d == 0, t
    x0, y_top = t.c, t.f
    tf_fine = [FINE, 0, x0, 0, -FINE, y_top]
    tf_coarse = [COARSE, 0, x0, 0, -COARSE, y_top]
    names = terrain_band_names(SCALES_M)

    whole = rect(ee, x0, y_top, 0, H, 0, W, COARSE)
    col = ee.ImageCollection(DATASET).filterBounds(whole.transform("EPSG:4326", 1))
    dem10 = (
        col.map(lambda i: i.select("elevation").resample("bilinear"))
        .mosaic()
        .reproject(crs="EPSG:32611", crsTransform=tf_fine)
        .toDouble()
    )
    reducer = (
        ee.Reducer.max()
        .combine(ee.Reducer.percentile([90]), sharedInputs=True)
        .combine(ee.Reducer.stdDev(), sharedInputs=True)
    )
    feats = (
        terrain_image(ee, dem10)
        .reduceResolution(reducer=reducer, maxPixels=1024)
        .reproject(crs="EPSG:32611", crsTransform=tf_coarse)
        .select(names)
        .toFloat()
    )

    out = OUT / args.mode
    out.mkdir(parents=True, exist_ok=True)
    meta = {
        "dataset": DATASET,
        "license": "USGS, public domain",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scales_m": SCALES_M,
        "definitions": (
            "sigma_d = L/2, rho = L; Gaussian-derivative kernels from "
            "gems.terrain.gauss_kernels (truncate 4, exact on polynomials); "
            "slope deg; coherence of structure tensor; "
            "|largest Hessian eigenvalue| 1/m; "
            "summaries over 10 x 10 subpixels of 10 m"
        ),
        "crs": "EPSG:32611",
        "crsTransform_10m": tf_fine,
        "crsTransform_100m": tf_coarse,
        "reference_shape": [H, W],
        "bands": names,
        "mode": args.mode,
        "tasks": [],
    }

    def start(image, desc, region, transform):
        task = ee.batch.Export.image.toDrive(
            image=image,
            description=desc,
            folder=args.folder,
            fileNamePrefix=desc,
            region=region,
            crs="EPSG:32611",
            crsTransform=transform,
            maxPixels=int(1e10),
        )
        task.start()
        meta["tasks"].append({"description": desc, "id": task.id})
        print(f"started {desc}: task {task.id}")

    if args.mode == "test":
        (r, c), n = fault_window((H, W))
        meta["window_rc"], meta["window_cells"], meta["halo_cells"] = (
            [r, c],
            WINDOW,
            HALO,
        )
        print(
            f"test window rows {r}-{r + WINDOW}, cols {c}-{c + WINDOW} ({n:,} known fault pixels)"
        )
        start(
            feats,
            "terrain_v5a_test_100m",
            rect(ee, x0, y_top, r, r + WINDOW, c, c + WINDOW, COARSE),
            tf_coarse,
        )
        k = int(COARSE / FINE)
        start(
            dem10.toFloat(),
            "terrain_v5a_test_dem10m",
            rect(
                ee,
                x0,
                y_top,
                (r - HALO) * k,
                (r + WINDOW + HALO) * k,
                (c - HALO) * k,
                (c + WINDOW + HALO) * k,
                FINE,
            ),
            tf_fine,
        )
    else:
        edges = np.linspace(0, H, args.strips + 1).round().astype(int)
        for i, (r0, r1) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
            start(
                feats,
                f"terrain_v5a_full_strip{i + 1}of{args.strips}",
                rect(ee, x0, y_top, r0, r1, 0, W, COARSE),
                tf_coarse,
            )

    (out / "export_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"metadata -> {out / 'export_meta.json'}")
    print("Follow the tasks at https://code.earthengine.google.com/tasks")
    print("then download the files from Drive to", out)


if __name__ == "__main__":
    main()
