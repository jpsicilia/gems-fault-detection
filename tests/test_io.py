"""Tests for submission writing and validation, on a small synthetic grid."""

import numpy as np
import rasterio
from rasterio.transform import from_origin

from gems.io import read_raster, validate_submission, write_submission


def make_reference(path, shape=(10, 12)):
    data = np.zeros(shape, dtype=np.float32)
    data[0, :] = np.nan  # simulate pixels outside the study area
    profile = dict(
        driver="GTiff",
        height=shape[0],
        width=shape[1],
        count=1,
        dtype="float32",
        crs="EPSG:32611",
        transform=from_origin(300000, 4400000, 100, 100),
        nodata=np.nan,
    )
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data, 1)
    return path


def test_written_submission_is_valid(tmp_path):
    ref = make_reference(tmp_path / "sample.tif")
    pred = np.random.default_rng(0).random((10, 12))
    out = write_submission(pred, ref, tmp_path / "sub.tif")
    assert validate_submission(out, ref) == []


def test_submission_keeps_reference_nan_mask(tmp_path):
    ref = make_reference(tmp_path / "sample.tif")
    out = write_submission(np.ones((10, 12)), ref, tmp_path / "sub.tif")
    arr, _, _ = read_raster(out)
    assert np.isnan(arr[0, 0, :]).all()
    assert not np.isnan(arr[0, 1:, :]).any()


def test_validation_flags_wrong_crs(tmp_path):
    ref = make_reference(tmp_path / "sample.tif")
    bad = tmp_path / "bad.tif"
    with rasterio.open(ref) as src:
        profile = src.profile.copy()
    profile.update(crs="EPSG:4326")
    with rasterio.open(bad, "w", **profile) as dst:
        dst.write(np.zeros((10, 12), dtype=np.float32), 1)
    assert any("CRS" in p for p in validate_submission(bad, ref))


def test_missing_predictions_inside_reference_are_filled(tmp_path):
    ref = make_reference(tmp_path / "sample.tif")
    pred = np.full((10, 12), 0.7)
    pred[5, 5] = np.nan  # e.g. a pixel with no feature data
    out = write_submission(pred, ref, tmp_path / "sub.tif")
    arr, _, _ = read_raster(out)
    assert arr[0, 5, 5] == np.float32(0.7)


def test_zero_fill(tmp_path):
    ref = make_reference(tmp_path / "sample.tif")
    pred = np.full((10, 12), 0.7)
    pred[5, 5] = np.nan
    out = write_submission(pred, ref, tmp_path / "sub.tif", fill="zero")
    arr, _, _ = read_raster(out)
    assert arr[0, 5, 5] == 0.0
