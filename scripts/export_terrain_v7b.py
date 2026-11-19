"""Export the v7b terrain channels at 20 m from Earth Engine (input of the 20 m U-Net).

Source: USGS 3DEP 10 m (Earth Engine "USGS/3DEP/10m_collection"), public domain. The
provenance check of 2026-11-17 showed it is the lidar version in our area.

Pipeline (all server-side), on the same 10 m grid as v5a:
  1. each 3DEP image -> bilinear resampling; mosaic; reproject to EPSG:32611 on a 10 m
     grid nested in the reference 100 m grid.
  2. four channels with the kernels of ``gems.terrain.gauss_kernels``, defined as in
     ``gems.terrain.fine_features``: slope30 (deg), lap30 (1/m), relief200 (m), coh100.
  3. mean of the 2 x 2 subpixels -> a 20 m grid nested in the reference grid (5 x 5
     pixels per 100 m cell, same origin).
  4. multiplied by ``gems.terrain.FINE_INT16_SCALE``, rounded, clamped and cast to int16
     (half the size of float32); masked pixels -> ``NODATA_INT16``.

The full export is clipped to the valid area dilated by 2 km: the U-Net sees real relief
around the border, and the download is about half of the whole rectangle. The clip is
applied after the convolutions, so no channel sees an artificial edge.

Usage (from the repo root):
  python scripts/export_terrain_v7b.py --project <ee-project> --mode test
  python scripts/export_terrain_v7b.py --project <ee-project> --mode full --strips 8

``test`` exports the v5a test window (read from data/external/terrain_v5a/test/
export_meta.json) for ``scripts/check_terrain_v7b_test.py``, which recomputes it locally
from the 10 m DEM of the v5a test. Outputs go to Google Drive (folder ``--folder``);
download them to data/external/terrain_v7b/<mode>/. A metadata file is written there now.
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
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gems.terrain import (  # noqa: E402
    FINE_BANDS,
    FINE_INT16_SCALE,
    NODATA_INT16,
    gauss_kernels,
)

DATASET = "USGS/3DEP/10m_collection"
REFERENCE = Path("data/raw/example_submission.tiff")
FEATURES = Path("data/raw/gems-geodawn-numerical-features.tiff")
V5A_TEST_META = Path("data/external/terrain_v5a/test/export_meta.json")
OUT = Path("data/external/terrain_v7b")
FINE, MID, COARSE = 10.0, 20.0, 100.0
CLIP_CELL_M, CLIP_HALO_M = 2000.0, 2000.0


def ee_kernels(ee, sigma_px):
    """Row (1 x n) and column (n x 1) fixed kernels for g, dg, d2g (as in v5a)."""
    out = {}
    for name, w in zip(("g", "dg", "d2g"), gauss_kernels(sigma_px), strict=True):
        n, c = len(w), len(w) // 2
        w = [float(v) for v in w]
        out[name] = (
            ee.Kernel.fixed(n, 1, [w], c, 0, False),
            ee.Kernel.fixed(1, n, [[v] for v in w], 0, c, False),
        )
    return out


def fine_image(ee, dem10):
    """The four channels of ``gems.terrain.fine_features`` on the 10 m grid."""
    k = ee_kernels(ee, 15.0 / FINE)

    def sep(img, kx, ky, k=k):
        return img.convolve(k[kx][0]).convolve(k[ky][1])

    gx, gy = sep(dem10, "dg", "g"), sep(dem10, "g", "dg")
    slope = gx.hypot(gy).divide(FINE).atan().multiply(180.0 / math.pi)
    lap = sep(dem10, "d2g", "g").add(sep(dem10, "g", "d2g")).divide(FINE**2)

    s = ee_kernels(ee, 200.0 / FINE)
    relief = dem10.subtract(dem10.convolve(s["g"][0]).convolve(s["g"][1]))

    # coherence at L = 100 m, exactly as v5a: sigma_d = L / 2, rho = L
    kd, kr = ee_kernels(ee, 50.0 / FINE), ee_kernels(ee, 100.0 / FINE)

    def sep_d(img, kx, ky):
        return img.convolve(kd[kx][0]).convolve(kd[ky][1])

    def smooth(img):
        return img.convolve(kr["g"][0]).convolve(kr["g"][1])

    hx, hy = sep_d(dem10, "dg", "g"), sep_d(dem10, "g", "dg")
    jxx, jyy, jxy = smooth(hx.multiply(hx)), smooth(hy.multiply(hy)), smooth(hx.multiply(hy))
    root = jxx.subtract(jyy).pow(2).add(jxy.pow(2).multiply(4)).sqrt()
    coh = root.divide(jxx.add(jyy).add(1e-12)).pow(2)

    bands = {"slope30": slope, "lap30": lap, "relief200": relief, "coh100": coh}
    return ee.Image.cat([bands[n].rename(n) for n in FINE_BANDS])


def to_int16(ee, img):
    """value * scale, rounded and clamped to int16; masked pixels -> NODATA_INT16."""
    parts = [
        img.select(n).multiply(FINE_INT16_SCALE[n]).round().clamp(-32767, 32767) for n in FINE_BANDS
    ]
    return ee.Image.cat(parts).toInt16().unmask(NODATA_INT16, False).toInt16()


def rect(ee, x0, y_top, r0, r1, c0, c1, px):
    """Rectangle of grid rows [r0, r1) and cols [c0, c1), inset 1 m (exact pixel set)."""
    return ee.Geometry.Rectangle(
        [x0 + c0 * px + 1, y_top - r1 * px + 1, x0 + c1 * px - 1, y_top - r0 * px - 1],
        "EPSG:32611",
        False,
    )


def valid_region(ee, x0, y_top):
    """The valid area on 2 km cells, dilated by 2 km, as an Earth Engine MultiPolygon."""
    from rasterio import features
    from rasterio.transform import Affine

    with rasterio.open(FEATURES) as s:
        b1 = s.read(1, masked=True)
    valid = ~np.ma.getmaskarray(b1) & np.isfinite(b1.filled(np.nan))
    f = int(round(CLIP_CELL_M / COARSE))
    h, w = valid.shape
    hc, wc = -(-h // f), -(-w // f)
    pad = np.zeros((hc * f, wc * f), dtype=bool)
    pad[:h, :w] = valid
    coarse = pad.reshape(hc, f, wc, f).any(axis=(1, 3))
    n_dil = int(math.ceil(CLIP_HALO_M / CLIP_CELL_M))
    coarse = ndimage.binary_dilation(coarse, structure=np.ones((3, 3), bool), iterations=n_dil)
    tf = Affine(CLIP_CELL_M, 0, x0, 0, -CLIP_CELL_M, y_top)
    polys = []
    for geom, v in features.shapes(coarse.astype(np.uint8), mask=coarse, transform=tf):
        if v == 1:
            polys.append([[[float(x), float(y)] for x, y in ring] for ring in geom["coordinates"]])
    n_vertices = sum(len(ring) for poly in polys for ring in poly)
    info = {
        "cell_m": CLIP_CELL_M,
        "halo_m": CLIP_HALO_M,
        "polygons": len(polys),
        "vertices": n_vertices,
        "share_of_rectangle": float(coarse.mean()),
    }
    return ee.Geometry.MultiPolygon(polys, "EPSG:32611", False), info


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--project", required=True, help="Earth Engine cloud project id")
    ap.add_argument("--mode", choices=("test", "full"), required=True)
    ap.add_argument("--strips", type=int, default=8, help="full mode: number of horizontal strips")
    ap.add_argument("--folder", default="gems_terrain_v7b", help="Google Drive folder")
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
    k = int(COARSE / MID)  # 5 pixels of 20 m per 100 m cell
    tf_fine = [FINE, 0, x0, 0, -FINE, y_top]
    tf_mid = [MID, 0, x0, 0, -MID, y_top]

    whole = rect(ee, x0, y_top, 0, H, 0, W, COARSE)
    col = ee.ImageCollection(DATASET).filterBounds(whole.transform("EPSG:4326", 1))
    dem10 = (
        col.map(lambda i: i.select("elevation").resample("bilinear"))
        .mosaic()
        .reproject(crs="EPSG:32611", crsTransform=tf_fine)
        .toDouble()
    )
    feats20 = (
        fine_image(ee, dem10)
        .reduceResolution(reducer=ee.Reducer.mean(), maxPixels=64)
        .reproject(crs="EPSG:32611", crsTransform=tf_mid)
    )

    out = OUT / args.mode
    out.mkdir(parents=True, exist_ok=True)
    meta = {
        "dataset": DATASET,
        "license": "USGS, public domain",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "bands": list(FINE_BANDS),
        "int16_scale": FINE_INT16_SCALE,
        "nodata": NODATA_INT16,
        "definitions": (
            "gems.terrain.fine_features on the 10 m grid, then mean of 2 x 2 subpixels; "
            "slope30 deg (sigma_d 15 m); lap30 = hxx + hyy 1/m (sigma_d 15 m); "
            "relief200 = dem - gauss(dem, sigma 200 m) m; coh100 structure-tensor "
            "coherence (sigma_d 50 m, rho 100 m); stored as round(value * scale) int16"
        ),
        "crs": "EPSG:32611",
        "crsTransform_10m": tf_fine,
        "crsTransform_20m": tf_mid,
        "reference_shape": [H, W],
        "shape_20m": [H * k, W * k],
        "mode": args.mode,
        "tasks": [],
    }

    def start(image, desc, region):
        task = ee.batch.Export.image.toDrive(
            image=image,
            description=desc,
            folder=args.folder,
            fileNamePrefix=desc,
            region=region,
            crs="EPSG:32611",
            crsTransform=tf_mid,
            maxPixels=int(1e11),
        )
        task.start()
        meta["tasks"].append({"description": desc, "id": task.id})
        print(f"started {desc}: task {task.id}")

    if args.mode == "test":
        if not V5A_TEST_META.exists():
            sys.exit(f"missing {V5A_TEST_META}: the v7b test reuses the v5a test window")
        v5 = json.loads(V5A_TEST_META.read_text())
        (r, c), n = v5["window_rc"], int(v5["window_cells"])
        meta["window_rc"], meta["window_cells"] = [r, c], n
        print(f"test window (v5a): rows {r}-{r + n}, cols {c}-{c + n} of the 100 m grid")
        start(
            to_int16(ee, feats20),
            "terrain_v7b_test_20m",
            rect(ee, x0, y_top, r, r + n, c, c + n, COARSE),
        )
    else:
        region, info = valid_region(ee, x0, y_top)
        meta["clip"] = info
        print(
            f"clip: valid area + {CLIP_HALO_M / 1000:.0f} km on {CLIP_CELL_M / 1000:.0f} km cells, "
            f"{info['share_of_rectangle']:.0%} of the rectangle, {info['vertices']:,} vertices"
        )
        img = to_int16(ee, feats20.clip(region))
        edges = np.linspace(0, H, args.strips + 1).round().astype(int)
        for i, (r0, r1) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
            start(
                img,
                f"terrain_v7b_full_strip{i + 1}of{args.strips}",
                rect(ee, x0, y_top, r0, r1, 0, W, COARSE),
            )

    (out / "export_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"metadata -> {out / 'export_meta.json'}")
    print("Follow the tasks at https://code.earthengine.google.com/tasks")
    print("then download the files from Drive to", out)


if __name__ == "__main__":
    main()
