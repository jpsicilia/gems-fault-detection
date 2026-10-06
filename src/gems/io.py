"""Reading the challenge rasters and writing submissions in the required format.

Submission requirements (challenge page): EPSG:32611, 100 m resolution, same
bounds as the training data, NaN outside the bounds, a single float32 band with
values in [0, 1].
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import rasterio

logger = logging.getLogger(__name__)


def read_raster(path: Path) -> tuple[np.ndarray, dict, list[str | None]]:
    """Read every band as float32 with nodata converted to NaN.

    Returns:
        (array with shape (bands, rows, cols), rasterio profile, band descriptions)
    """
    with rasterio.open(path) as src:
        arr = src.read().astype(np.float32)
        if src.nodata is not None and not np.isnan(src.nodata):
            arr[arr == src.nodata] = np.nan
        profile = src.profile.copy()
        names = list(src.descriptions)
        logger.info(
            "Read %s: %s bands, %sx%s, CRS %s", path, src.count, src.height, src.width, src.crs
        )
    return arr, profile, names


def write_submission(pred: np.ndarray, reference: Path, out_path: Path) -> Path:
    """Write a 2-D prediction as a submission GeoTIFF on the reference grid.

    Pixels that are NaN in the reference (e.g. the sample submission) are set to NaN.
    """
    with rasterio.open(reference) as ref:
        profile = ref.profile.copy()
        ref_band = ref.read(1).astype(np.float32)
        if ref.nodata is not None and not np.isnan(ref.nodata):
            ref_band[ref_band == ref.nodata] = np.nan
    if pred.shape != ref_band.shape:
        raise ValueError(f"Prediction shape {pred.shape} != reference {ref_band.shape}")

    out = np.clip(pred.astype(np.float32), 0.0, 1.0)
    out[np.isnan(ref_band)] = np.nan
    profile.update(count=1, dtype="float32", nodata=np.nan, compress="deflate")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(out, 1)
    logger.info("Wrote submission to %s", out_path)
    return out_path


def validate_submission(path: Path, reference: Path) -> list[str]:
    """Check a submission against the format rules. Returns a list of problems (empty = OK)."""
    problems = []
    with rasterio.open(path) as sub, rasterio.open(reference) as ref:
        if sub.count != 1:
            problems.append(f"Expected 1 band, found {sub.count}")
        if sub.dtypes[0] != "float32":
            problems.append(f"Expected float32, found {sub.dtypes[0]}")
        if sub.crs != ref.crs:
            problems.append(f"CRS {sub.crs} != reference {ref.crs}")
        if not np.allclose(sub.res, ref.res):
            problems.append(f"Resolution {sub.res} != reference {ref.res}")
        if not np.allclose(tuple(sub.bounds), tuple(ref.bounds)):
            problems.append(f"Bounds {tuple(sub.bounds)} != reference {tuple(ref.bounds)}")
        if (sub.height, sub.width) != (ref.height, ref.width):
            problems.append("Shape differs from reference")
        values = sub.read(1)
        valid = values[~np.isnan(values)]
        if valid.size and (valid.min() < 0 or valid.max() > 1):
            problems.append(f"Values outside [0, 1]: min {valid.min()}, max {valid.max()}")
    return problems
