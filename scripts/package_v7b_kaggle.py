"""Build the two private Kaggle datasets for the v7b U-Net (notebook 24).

data/kaggle/gems-v7b-inputs/   (upload once, about 1 GB)
  x100.npz          int8 (C100, H, W): the competition bands and the 27 v5a terrain
                    features (Gauss rank, ``gems.normalize``), then a valid mask and the
                    share of competition bands missing at each cell
  x20.npz           int8 (4, 5H, 5W): the v7b 20 m channels (Gauss rank)
  fold_plan_5km.npz, fold_plan_10km.npz, fold_plan_1km.npz   copies of data/interim
  masks.npz         ref_valid (pixels the evaluator scores), fault_all (all known faults)
  lgbm_v5a_5km.npz, lgbm_v5a_10km.npz   float16 (5, H, W): the cached LightGBM v5a folds
  lgbm_v5a_full.npz float16 (H, W): the cached v5a model on all faults (R07's raw map)
  meta.json         grid, channel names, normalisation summary, sizes, sha256, git commit
data/kaggle/gems-code/          (re-upload when the code changes, about 200 kB)
  gems/*.py         a copy of src/gems
  VERSION.txt       git commit and date

The Gauss rank of every channel is fitted on the whole valid area (never per tile).
Missing values become 0 (the median); the mask channels say where data is missing.

Checks (the script stops if one fails):
  - the 20 m export covers the valid area (nodata < 0.1 % of the valid 20 m pixels);
  - nesting: the 5 x 5 mean of the 20 m slope30 correlates with the v5a slope30_p90 of the
    same cell (r >= 0.9) clearly better (+0.02) than with any neighbour cell (a one-cell
    shift would mean the 20 m grid is not aligned with the 100 m grid);
  - every 100 m channel is finite on the valid area after normalisation.

This script uploads nothing and never reads Kaggle credentials. Create both datasets in
the Kaggle web UI (New Dataset -> drag the files -> keep "Private"). Both must stay Private.
Usage (from the repo root): python scripts/package_v7b_kaggle.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gems.featurize import read_bands  # noqa: E402
from gems.lgbm import cached_preds  # noqa: E402
from gems.normalize import INT8_SCALE, gauss_rank_apply, gauss_rank_fit, to_int8  # noqa: E402
from gems.terrain import (  # noqa: E402
    FINE_BANDS,
    FINE_INT16_SCALE,
    NODATA_INT16,
    load_exports,
    terrain_band_names,
)

FEATURES = Path("data/raw/gems-geodawn-numerical-features.tiff")
FAULTS = Path("data/raw/existing_faults.tiff")
REFERENCE = Path("data/raw/example_submission.tiff")
V5A_DIR = Path("data/external/terrain_v5a/full")
V7B_DIR = Path("data/external/terrain_v7b/full")
PLANS = {k: Path(f"data/interim/fold_plan_{k}.npz") for k in ("5km", "10km", "1km")}
PRED_DIR = Path("data/interim/preds")
INT16_CACHE = Path("data/interim/terrain_v7b_20m_int16.npy")
OUT_INPUTS = Path("data/kaggle/gems-v7b-inputs")
OUT_CODE = Path("data/kaggle/gems-code")
K = 5  # 20 m pixels per 100 m cell


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:
        return "unknown"


def knots_summary(knots) -> dict:
    q, z = knots
    return {
        "n_knots": int(q.size),
        "q01": float(np.interp(-2.326, z, q)) if q.size > 1 else float(q[0]),
        "q50": float(np.interp(0.0, z, q)) if q.size > 1 else float(q[0]),
        "q99": float(np.interp(2.326, z, q)) if q.size > 1 else float(q[0]),
    }


def build_x100(valid, ref_t, shape, rng):
    bands, band_names = read_bands(FEATURES)
    assert bands.shape[1:] == shape, f"features {bands.shape} vs reference {shape}"
    meta5 = json.loads((V5A_DIR / "export_meta.json").read_text())
    names_t = terrain_band_names(tuple(meta5["scales_m"]))
    assert meta5["bands"] == names_t, "v5a export does not match gems.terrain"
    pieces = sorted(V5A_DIR.glob("terrain_v5a_full_*.tif"))
    terrain = load_exports(pieces, ref_t, shape, len(names_t))
    names = [f"band__{n}" for n in band_names] + [f"dem10m__{n}" for n in names_t]
    n_ch = len(names) + 2
    x = np.zeros((n_ch, *shape), dtype=np.int8)
    summary = {}
    nan_in_valid = {}
    for i, name in enumerate(names):
        src = bands[i] if i < len(band_names) else terrain[i - len(band_names)]
        nan_in_valid[name] = float(np.isnan(src[valid]).mean())
        knots = gauss_rank_fit(src[valid], seed=int(rng.integers(1 << 31)))
        z = gauss_rank_apply(src, knots)
        assert np.isfinite(z[valid]).all(), name
        x[i] = to_int8(z)
        summary[name] = knots_summary(knots)
    missing = np.isnan(bands).mean(axis=0)
    x[-2] = to_int8(valid.astype(np.float32))  # 1 -> 36
    x[-1] = to_int8(np.where(valid, missing, 0.0))
    names += ["mask__valid", "mask__missing_share"]
    worst = sorted(nan_in_valid.items(), key=lambda kv: -kv[1])[:5]
    print("  NaN share inside the valid area, worst channels:", {k: round(v, 4) for k, v in worst})
    slope_p90 = terrain[names_t.index("slope30_p90")].copy()
    return x, names, summary, nan_in_valid, slope_p90


def load_20m(ref_t, shape):
    meta7 = json.loads((V7B_DIR / "export_meta.json").read_text())
    assert meta7["bands"] == list(FINE_BANDS), "v7b export does not match gems.terrain"
    assert meta7["int16_scale"] == FINE_INT16_SCALE and meta7["nodata"] == NODATA_INT16
    shape20 = (K * shape[0], K * shape[1])
    pieces = sorted(V7B_DIR.glob("terrain_v7b_full_*.tif"))
    if not pieces:
        sys.exit(f"no terrain_v7b_full_*.tif in {V7B_DIR}: download the export first")
    if INT16_CACHE.exists():
        mm = np.load(INT16_CACHE, mmap_mode="r")
        assert mm.shape == (len(FINE_BANDS), *shape20)
        print(f"  20 m stack from the cache {INT16_CACHE}")
        return mm, meta7
    tmp = INT16_CACHE.with_name(INT16_CACHE.name + ".part")
    mm = np.lib.format.open_memmap(
        tmp, mode="w+", dtype=np.int16, shape=(len(FINE_BANDS), *shape20)
    )
    mm[:] = NODATA_INT16
    load_exports(pieces, ref_t, shape20, len(FINE_BANDS), pixel_size_m=20.0, out=mm)
    mm.flush()
    del mm
    tmp.rename(INT16_CACHE)  # complete file only
    print(f"  {len(pieces)} pieces placed on the 20 m grid -> {INT16_CACHE}")
    return np.load(INT16_CACHE, mmap_mode="r"), meta7


def check_nesting(slope20_int16, slope_p90, valid, rng):
    """r between the 5 x 5 mean of the 20 m slope30 and the v5a slope30_p90, for shifts."""
    h, w = valid.shape
    mean100 = np.full((h, w), np.nan, dtype=np.float32)
    for a in range(0, h, 200):
        b = min(a + 200, h)
        blk = slope20_int16[K * a : K * b].astype(np.float32)
        blk[blk == NODATA_INT16] = np.nan
        with warnings.catch_warnings():  # all-nodata cells stay NaN, silently
            warnings.simplefilter("ignore", category=RuntimeWarning)
            mean100[a:b] = np.nanmean(blk.reshape(b - a, K, w, K), axis=(1, 3))
    mean100 /= FINE_INT16_SCALE["slope30"]
    inner = np.zeros_like(valid)
    inner[2:-2, 2:-2] = valid[2:-2, 2:-2]
    idx = np.flatnonzero(inner.ravel())
    idx = rng.choice(idx, size=min(500_000, idx.size), replace=False)
    r0, c0 = np.divmod(idx, w)
    out = {}
    for dr, dc in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]:
        a, b = mean100[r0 + dr, c0 + dc], slope_p90[r0, c0]
        ok = np.isfinite(a) & np.isfinite(b)
        out[(dr, dc)] = float(np.corrcoef(a[ok], b[ok])[0, 1])
    return out


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    OUT_INPUTS.mkdir(parents=True, exist_ok=True)

    with rasterio.open(REFERENCE) as s:
        ref_t, shape = s.transform, (s.height, s.width)
        ref = s.read(1, masked=True)
    ref_valid = ~np.ma.getmaskarray(ref) & np.isfinite(ref.filled(np.nan))
    with np.load(PLANS["5km"]) as z:
        valid = z["valid"].astype(bool)
        labels = z["labels"]
    assert valid.shape == shape
    with rasterio.open(FAULTS) as s:
        fault_all = np.nan_to_num(s.read(1).astype("float32"), nan=0.0) > 0.5
    same = ((labels > 0)[valid] == fault_all[valid]).mean()
    assert same > 0.999, f"plan labels differ from the faults file ({same:.4%} agree)"

    print("1/5 the 100 m stack (competition bands + v5a terrain + masks)")
    x100, names100, summary100, nan100, slope_p90 = build_x100(valid, ref_t, shape, rng)

    print("2/5 the 20 m stack (v7b export)")
    mm, meta7 = load_20m(ref_t, shape)
    v20_cells = np.flatnonzero(valid.ravel())
    pick = rng.choice(v20_cells, size=min(2_000_000, v20_cells.size), replace=True)
    pr, pc = np.divmod(pick, shape[1])
    pr, pc = K * pr + rng.integers(0, K, pick.size), K * pc + rng.integers(0, K, pick.size)
    nodata_share = float((mm[0][pr, pc] == NODATA_INT16).mean())
    print(f"  nodata among sampled valid 20 m pixels: {nodata_share:.4%}")
    assert nodata_share < 1e-3, "the 20 m export does not cover the valid area"

    nest = check_nesting(mm[0], slope_p90, valid, rng)
    print("  nesting check, r(mean of 20 m slope30, v5a slope30_p90) by shift (rows, cols):")
    for k, v in nest.items():
        print(f"    {k}: {v:.4f}")
    shifted = max(v for k, v in nest.items() if k != (0, 0))
    assert nest[(0, 0)] >= 0.9 and nest[(0, 0)] >= shifted + 0.02, "20 m grid is not nested"

    x20 = np.zeros((len(FINE_BANDS), K * shape[0], K * shape[1]), dtype=np.int8)
    summary20 = {}
    for i, name in enumerate(FINE_BANDS):
        ch = np.asarray(mm[i])
        sample = ch[pr, pc].astype(np.float64)
        sample = sample[sample != NODATA_INT16] / FINE_INT16_SCALE[name]
        knots = gauss_rank_fit(sample, seed=int(rng.integers(1 << 31)))
        for a in range(0, ch.shape[0], 2000):
            blk = ch[a : a + 2000].astype(np.float32)
            blk[blk == NODATA_INT16] = np.nan
            x20[i, a : a + 2000] = to_int8(gauss_rank_apply(blk / FINE_INT16_SCALE[name], knots))
        summary20[name] = knots_summary(knots)
        print(f"  {name}: median {summary20[name]['q50']:.4g}, p99 {summary20[name]['q99']:.4g}")
        del ch
    del mm

    print("3/5 writing the inputs dataset")
    np.savez_compressed(OUT_INPUTS / "x100.npz", x=x100, names=np.array(names100))
    del x100
    np.savez_compressed(OUT_INPUTS / "x20.npz", x=x20, names=np.array(FINE_BANDS))
    del x20
    for p in PLANS.values():
        shutil.copy2(p, OUT_INPUTS / p.name)
    np.savez_compressed(OUT_INPUTS / "masks.npz", ref_valid=ref_valid, fault_all=fault_all)
    lgbm_files = {}
    for km in ("5km", "10km"):
        preds = cached_preds(PRED_DIR, f"lgbm_v5a_terrain_{km}", 5)
        np.savez_compressed(OUT_INPUTS / f"lgbm_v5a_{km}.npz", p=np.stack(preds).astype(np.float16))
        lgbm_files[km] = f"lgbm_v5a_{km}.npz"
        del preds
    full = PRED_DIR / "lgbm_v5a_terrain_full_fold0.npy"
    if full.exists():
        np.savez_compressed(OUT_INPUTS / "lgbm_v5a_full.npz", p=np.load(full).astype(np.float16))
        lgbm_files["full"] = "lgbm_v5a_full.npz"
    else:
        print(f"  (no {full}: the full v5a map is left out; only needed for the final blend)")

    print("4/5 the code dataset")
    if OUT_CODE.exists():
        shutil.rmtree(OUT_CODE)
    (OUT_CODE / "gems").mkdir(parents=True)
    for f in sorted(Path("src/gems").glob("*.py")):
        shutil.copy2(f, OUT_CODE / "gems" / f.name)
    commit = git_commit()
    built = time.strftime("%Y-%m-%d %H:%M")
    (OUT_CODE / "VERSION.txt").write_text(f"commit {commit}\nbuilt {built}\n")

    print("5/5 meta.json")
    files = {}
    for f in sorted(OUT_INPUTS.iterdir()):
        if f.name != "meta.json":
            files[f.name] = {"bytes": f.stat().st_size, "sha256": sha256(f)}
    meta = {
        "dataset": "gems-v7b-inputs",
        "private": "must stay Private on Kaggle (competition data)",
        "created": time.strftime("%Y-%m-%d %H:%M"),
        "git_commit": commit,
        "grid": {
            "crs": "EPSG:32611",
            "transform_100m": list(ref_t)[:6],
            "shape_100m": list(shape),
            "shape_20m": [K * shape[0], K * shape[1]],
        },
        "int8_scale": INT8_SCALE,
        "x100_channels": names100,
        "x20_channels": list(FINE_BANDS),
        "nan_share_in_valid_100m": nan100,
        "gauss_rank_100m": summary100,
        "gauss_rank_20m": summary20,
        "nesting_check": {str(k): v for k, v in nest.items()},
        "nodata_share_20m_in_valid": nodata_share,
        "v7b_export": {k: meta7[k] for k in ("created_utc", "definitions", "int16_scale")},
        "lgbm_files": lgbm_files,
        "files": files,
    }
    (OUT_INPUTS / "meta.json").write_text(json.dumps(meta, indent=1))
    total = sum(v["bytes"] for v in files.values())
    print(f"\n{OUT_INPUTS}: {len(files) + 1} files, {total / 1e9:.2f} GB")
    for name, v in files.items():
        print(f"  {name:<22} {v['bytes'] / 1e6:9.1f} MB")
    print(f"{OUT_CODE}: {len(list((OUT_CODE / 'gems').glob('*.py')))} modules, commit {commit}")
    minutes = (time.time() - t0) / 60
    print(f"done in {minutes:.1f} min. Upload both folders as PRIVATE Kaggle datasets.")


if __name__ == "__main__":
    main()
