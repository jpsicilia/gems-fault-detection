"""Is the Earth Engine 3DEP 10 m DEM the lidar version in our area?

The Earth Engine collection USGS/3DEP/10m_collection lists availability up to
2022-05-04, and 731 of the 894 lidar tiles of the area come from 2020-2021
projects. If Earth Engine holds an older 1/3" release, v5a was built on a
pre-lidar DEM.

Compares, on the 10 m grid of the test window (export_terrain_v5a.py --mode test):
  L  one 1 m lidar tile of NV_WestCentral_EarthMRI_2020 (from the competition's
     tnm_items.json), averaged to 10 m          -> the reference
  G  the 10 m DEM Earth Engine used (terrain_v5a_test_dem10m.tif)
  U  the current USGS 1/3" tile(s), resampled bilinearly to 10 m (as Earth Engine does)

Rule (written before running): a DEM "is the lidar version" when, against L,
corr(curv30) >= 0.90 and corr(slope30) >= 0.95, on the lidar tile minus a 700 m
border. If G is not and U is: download the current 1/3" tiles and recompute v5a
locally with gems.terrain (v5a'). Only then is v5a interpreted.

Usage (repo root): python scripts/check_dem_provenance.py
Writes data/external/dem_provenance/ (the 1 m tile, ~260 MB, and provenance.png).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from rasterio.vrt import WarpedVRT
from rasterio.warp import Resampling, reproject, transform_bounds
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gems.linearity import nearest_fill  # noqa: E402
from gems.terrain import terrain_features  # noqa: E402

GEE_DEM = Path("data/external/terrain_v5a/test/terrain_v5a_test_dem10m.tif")
TNM = Path("data/raw/tnm_items.json")
OUT = Path("data/external/dem_provenance")
PROJECT = "EarthMRI_2020"
ENV = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR", "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif"}
USGS_13 = (
    "https://rockyweb.usgs.gov/vdelivery/Datasets/Staged/Elevation/13/TIFF/current/"
    "n{n:02d}w{w:03d}/USGS_13_n{n:02d}w{w:03d}.tif"
)
USGS_13_S3 = (
    "https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/13/TIFF/current/"
    "n{n:02d}w{w:03d}/USGS_13_n{n:02d}w{w:03d}.tif"
)
BORDER_M = 700.0
RULE = {"curv30": 0.90, "slope30": 0.95}


def header(url):
    try:
        with (
            rasterio.Env(**ENV),
            rasterio.open(url if Path(url).exists() else "/vsicurl/" + url) as s,
        ):
            return url, s.crs, tuple(s.bounds)
    except Exception:
        return url, None, None


def pick_tile(urls, g_crs, g_bounds):
    """A lidar tile fully inside the Earth Engine window, 1 km from its edges."""
    with ThreadPoolExecutor(16) as ex:
        heads = [h for h in ex.map(header, urls) if h[1] is not None]
    x0, y0, x1, y1 = g_bounds
    best = None
    for url, crs, b in heads:
        bx0, by0, bx1, by1 = transform_bounds(crs, g_crs, *b)
        inside = bx0 > x0 + 1000 and by0 > y0 + 1000 and bx1 < x1 - 1000 and by1 < y1 - 1000
        if inside:
            d = math.hypot((bx0 + bx1) / 2 - (x0 + x1) / 2, (by0 + by1) / 2 - (y0 + y1) / 2)
            if best is None or d < best[0]:
                best = (d, url)
    return None if best is None else best[1]


def download(url, dest):
    if Path(url).exists():
        return Path(url)
    if dest.exists():
        return dest
    tmp = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as fh:
        total, done, step = int(r.headers.get("Content-Length", 0)), 0, 50 * 2**20
        nxt = step
        while chunk := r.read(2**20):
            fh.write(chunk)
            done += len(chunk)
            if done >= nxt:
                print(f"  {done / 2**20:.0f} / {total / 2**20:.0f} MB")
                nxt += step
    tmp.rename(dest)
    return dest


def onto_grid(src_path_or_url, shape, transform, crs, resampling):
    """Resample a raster onto the given grid (NaN where it has no data)."""
    path = str(src_path_or_url)
    if not Path(path).exists():
        path = "/vsicurl/" + path
    with rasterio.Env(**ENV), rasterio.open(path) as src:
        if resampling == Resampling.average:  # 1 m -> 10 m: read once and average
            dst = np.full(shape, np.nan, dtype=np.float32)
            reproject(
                src.read(1).astype(np.float32),
                dst,
                src_transform=src.transform,
                src_crs=src.crs,
                src_nodata=src.nodata,
                dst_transform=transform,
                dst_crs=crs,
                dst_nodata=np.nan,
                resampling=resampling,
            )
            return dst
        with WarpedVRT(
            src,
            crs=crs,
            transform=transform,
            width=shape[1],
            height=shape[0],
            resampling=resampling,
            src_nodata=src.nodata,
            nodata=np.nan,
            dtype="float32",
        ) as vrt:
            return vrt.read(1)


def hillshade(dem, px=10.0, az=315.0, alt=45.0):
    gy, gx = np.gradient(dem, px)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    a, z = np.radians(az), np.radians(90 - alt)
    return np.cos(z) * np.cos(slope) + np.sin(z) * np.sin(slope) * np.cos(a - aspect)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--lidar", help="override: path or URL of the 1 m tile")
    ap.add_argument("--usgs", nargs="*", help="override: paths or URLs of the 1/3 arc-second tiles")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    with rasterio.open(GEE_DEM) as s:
        G = s.read(1).astype(np.float32)
        g_tf, g_crs, g_bounds = s.transform, s.crs, tuple(s.bounds)
    assert abs(g_tf.a - 10) < 1e-6, g_tf
    print(f"Earth Engine DEM: {G.shape}, bounds {tuple(round(b) for b in g_bounds)}")

    url = args.lidar
    if url is None:
        urls = [u for u in json.loads(TNM.read_text()) if PROJECT in u]
        print(f"{len(urls)} {PROJECT} tiles; reading headers to find one inside the window ...")
        url = pick_tile(urls, g_crs, g_bounds)
        if url is None:
            sys.exit("no EarthMRI_2020 tile lies fully inside the test window: pass --lidar")
    name = url.rsplit("/", 1)[-1]
    print(f"lidar tile: {name}")
    lidar_path = download(url, OUT / name)
    L = onto_grid(lidar_path, G.shape, g_tf, g_crs, Resampling.average)

    usgs = args.usgs
    if usgs is None:
        lon0, lat0, lon1, lat1 = transform_bounds(g_crs, "EPSG:4269", *g_bounds)
        tiles = {(math.ceil(lat), math.ceil(-lon)) for lat in (lat0, lat1) for lon in (lon0, lon1)}
        usgs = [(USGS_13.format(n=n, w=w), USGS_13_S3.format(n=n, w=w)) for n, w in sorted(tiles)]
    else:
        usgs = [(u,) for u in usgs]
    U = np.full(G.shape, np.nan, dtype=np.float32)
    for options in usgs:
        print(f'USGS 1/3": {options[0].rsplit("/", 1)[-1]}')
        for i, u in enumerate(options):
            try:
                part = onto_grid(u, G.shape, g_tf, g_crs, Resampling.bilinear)
                break
            except Exception as e:
                if i == len(options) - 1:
                    raise
                nxt = options[i + 1].split("/")[2]
                print(f"  {u.split('/')[2]} failed ({str(e)[:60]}); trying {nxt}")
        U = np.where(np.isnan(U), part, U)

    # compare on the lidar tile minus a border (features need room for their kernels)
    have = np.isfinite(L) & np.isfinite(G) & np.isfinite(U)
    rows, cols = np.nonzero(have)
    r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    crop = (slice(r0, r1), slice(c0, c1))
    k = int(BORDER_M / 10)
    inner = ndimage.binary_erosion(have[crop], iterations=k)
    print(f"compared area: {inner.sum() * 1e-4:.1f} km2 (lidar tile minus {BORDER_M:.0f} m)")

    feats = {}
    for tag, D in (("L", L), ("G", G), ("U", U)):
        d = nearest_fill(D[crop])
        f = terrain_features(d, (30, 100), pixel_size_m=10.0)
        f["detail"] = (d - ndimage.gaussian_filter(d, 3)).astype(np.float32)
        feats[tag] = (d, f)

    dL, fL = feats["L"]
    verdict = {}
    print(
        f"\n{'vs lidar':<10} {'median dz':>10} {'rmse dz':>8} {'detail':>7} "
        + " ".join(f"{n:>9}" for n in ("slope30", "curv30", "coh30", "curv100"))
    )
    for tag in ("G", "U"):
        d, f = feats[tag]
        dz = (d - dL)[inner]
        med = float(np.median(dz))
        rmse = float(np.sqrt(np.mean((dz - med) ** 2)))
        detail = float(np.std(f["detail"][inner]) / np.std(fL["detail"][inner]))
        corr = {
            n: float(np.corrcoef(f[n][inner], fL[n][inner])[0, 1])
            for n in ("slope30", "curv30", "coh30", "curv100")
        }
        verdict[tag] = all(corr[n] >= v for n, v in RULE.items())
        print(
            f"{tag:<10} {med:10.2f} {rmse:8.2f} {detail:7.2f} "
            + " ".join(f"{corr[n]:9.3f}" for n in corr)
        )
    print("\n(detail: std of the 30 m high-pass vs lidar; ~1 = as much fine relief as lidar)")
    print(f"Earth Engine (G) is the lidar version: {'YES' if verdict['G'] else 'NO'}")
    print(f"USGS current (U) is the lidar version: {'YES' if verdict['U'] else 'NO'}")
    if verdict["G"]:
        print("-> keep v5a as exported; interpret notebook 19")
    elif verdict["U"]:
        print("-> download the current 1/3\" tiles and recompute v5a locally (v5a')")
    else:
        print("-> neither matches the lidar here: look at provenance.png before deciding")

    # figure: hillshades of a 5 x 5 km piece with the most relief, and G - L
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        n = 500
        rough = ndimage.uniform_filter(np.abs(fL["curv30"]) * inner, n)
        rr, cc = np.unravel_index(
            np.argmax(rough[n // 2 : -n // 2 or None, n // 2 : -n // 2 or None]),
            rough[n // 2 : -n // 2 or None, n // 2 : -n // 2 or None].shape,
        )
        win = (slice(rr, rr + n), slice(cc, cc + n))
        fig, ax = plt.subplots(1, 4, figsize=(20, 5.4))
        for a, (tag, title) in zip(
            ax[:3],
            (("L", "lidar 1 m -> 10 m"), ("G", "Earth Engine 10 m"), ("U", 'USGS 1/3" current')),
            strict=True,
        ):
            a.imshow(hillshade(feats[tag][0][win]), cmap="gray")
            a.set_title(title)
            a.axis("off")
        im = ax[3].imshow((feats["G"][0] - dL)[win], cmap="RdBu", vmin=-5, vmax=5)
        ax[3].set_title("Earth Engine - lidar (m)")
        ax[3].axis("off")
        fig.colorbar(im, ax=ax[3], fraction=0.046)
        fig.tight_layout()
        fig.savefig(OUT / "provenance.png", dpi=110)
        print(f"\nfigure -> {OUT / 'provenance.png'}")
    except Exception as e:  # the numbers above are what decides
        print(f"(figure skipped: {e})")


if __name__ == "__main__":
    main()
