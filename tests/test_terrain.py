"""Tests for the v5a terrain features (known answers on simple surfaces)."""

import numpy as np
import pytest
from scipy import ndimage

from gems.terrain import (
    block_summaries,
    gauss_kernels,
    load_exports,
    separable,
    terrain_band_names,
    terrain_features,
)


def test_kernels_close_to_scipy_and_exact_on_polynomials():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(60, 70))
    g, dg, d2g = gauss_kernels(3.0)
    for kx, ky, order in [
        (g, g, (0, 0)),
        (dg, g, (0, 1)),
        (g, dg, (1, 0)),
        (d2g, g, (0, 2)),
        (dg, dg, (1, 1)),
    ]:
        ref = ndimage.gaussian_filter(a, 3.0, order=order, mode="reflect", truncate=4.0)
        assert np.abs(separable(a, kx, ky) - ref).max() < 1e-2 * np.abs(ref).max() + 1e-12
    for sigma in (1.5, 5.0, 15.0):
        g, dg, d2g = gauss_kernels(sigma)
        x = np.arange(len(g)) - len(g) // 2
        assert np.sum(g) == pytest.approx(1.0)
        assert -np.sum(x * dg) == pytest.approx(1.0)
        assert np.sum(d2g) == pytest.approx(0.0, abs=1e-12)
        assert np.sum(x**2 * d2g) == pytest.approx(2.0)


def test_slope_of_a_plane():
    y, x = np.mgrid[:80, :80].astype(float)
    dem = 0.1 * x * 10.0  # 10 m pixels, rises 0.1 m per metre -> atan(0.1)
    f = terrain_features(dem, (30,), pixel_size_m=10.0)
    assert np.allclose(
        f["slope30"][20:60, 20:60],
        np.degrees(np.arctan(0.1)),
        atol=1e-4,
    )
    assert np.allclose(f["curv30"][20:60, 20:60], 0.0, atol=1e-9)


def test_curvature_does_not_depend_on_elevation():
    rng = np.random.default_rng(3)
    dem = ndimage.gaussian_filter(rng.normal(size=(80, 80)), 3) * 20
    a = terrain_features(dem, (30, 100), pixel_size_m=10.0)
    b = terrain_features(dem + 1500.0, (30, 100), pixel_size_m=10.0)
    for k in a:
        assert np.allclose(a[k], b[k], rtol=1e-4, atol=1e-7), k


def test_curvature_of_a_valley():
    _, x = np.mgrid[:120, :120].astype(float)
    xm = (x - 60) * 10.0  # metres
    dem = 0.002 * xm**2  # second derivative 0.004 1/m across, 0 along
    f = terrain_features(dem, (100,), pixel_size_m=10.0)
    assert np.allclose(f["curv100"][40:80, 40:80], 0.004, rtol=0.02)


def test_coherence_of_a_scarp_and_of_noise():
    _, x = np.mgrid[:120, :120].astype(float)
    scarp = 20.0 * np.tanh((x - 60) / 3.0)
    f = terrain_features(scarp, (100,), pixel_size_m=10.0)
    assert f["coh100"][40:80, 55:65].mean() > 0.9
    noise = ndimage.gaussian_filter(np.random.default_rng(1).normal(size=(120, 120)), 1.5)
    assert terrain_features(noise, (100,), pixel_size_m=10.0)["coh100"][30:90, 30:90].mean() < 0.4


def test_features_do_not_depend_on_axis_conventions():
    rng = np.random.default_rng(2)
    dem = ndimage.gaussian_filter(rng.normal(size=(90, 90)), 3) * 50
    f = terrain_features(dem, (30, 100), pixel_size_m=10.0)
    for flipped, undo in [
        (dem[::-1], lambda a: a[::-1]),
        (dem[:, ::-1], lambda a: a[:, ::-1]),
        (dem.T, lambda a: a.T),
    ]:
        g = terrain_features(flipped, (30, 100), pixel_size_m=10.0)
        for k in f:
            assert np.allclose(undo(g[k]), f[k], rtol=1e-4, atol=1e-6), k


def test_block_summaries():
    a = np.arange(400, dtype=float).reshape(20, 20)
    s = block_summaries(a, 10)
    block = a[:10, :10].ravel()
    assert s["max"].shape == (2, 2)
    assert s["max"][0, 0] == block.max()
    assert s["p90"][0, 0] == pytest.approx(np.percentile(block, 90))
    assert s["stdDev"][0, 0] == pytest.approx(block.std())
    with pytest.raises(ValueError):
        block_summaries(np.zeros((15, 20)), 10)


def test_band_names_are_ordered_and_unique():
    names = terrain_band_names()
    assert len(names) == 27 == len(set(names))
    assert names[0] == "slope30_max" and names[-1] == "curv300_stdDev"


def test_load_exports_places_pieces_on_the_grid(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    ref = from_origin(500_000, 4_400_000, 100, 100)
    shape = (6, 8)
    for name, (r0, c0, h, w) in {"a.tif": (0, 0, 3, 8), "b.tif": (3, 2, 3, 6)}.items():
        data = np.full((2, h, w), r0 + 1, dtype=np.float32)
        t = from_origin(500_000 + c0 * 100, 4_400_000 - r0 * 100, 100, 100)
        with rasterio.open(
            tmp_path / name,
            "w",
            driver="GTiff",
            height=h,
            width=w,
            count=2,
            dtype="float32",
            crs="EPSG:32611",
            transform=t,
        ) as dst:
            dst.write(data)
    cube = load_exports(sorted(tmp_path.glob("*.tif")), ref, shape, 2)
    assert np.all(cube[:, :3] == 1)
    assert np.all(cube[:, 3:, 2:] == 4)
    assert np.isnan(cube[:, 3:, :2]).all()

    bad = from_origin(500_050, 4_400_000, 100, 100)  # half a pixel off
    with rasterio.open(
        tmp_path / "c.tif",
        "w",
        driver="GTiff",
        height=1,
        width=1,
        count=2,
        dtype="float32",
        crs="EPSG:32611",
        transform=bad,
    ) as dst:
        dst.write(np.zeros((2, 1, 1), dtype=np.float32))
    with pytest.raises(ValueError):
        load_exports([tmp_path / "c.tif"], ref, shape, 2)
