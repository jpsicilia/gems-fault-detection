"""LightGBM pixel model for the practice exam (step 4).

``lgbm_model(...)`` returns a ``model(target, k)`` for ``run_practice``:

1. Training rows: every visible fault pixel (target = 1) plus a random sample
   of the other valid pixels (target = 0). Hidden packages are among the 0s,
   exactly like the unknown faults of the real exam (PU setting).
2. Fit a LightGBM classifier with fixed parameters (no tuning in v1).
3. Predict every valid pixel in chunks, NaN outside the valid area.

Each fold's prediction is cached as float16 in ``cache_dir`` under ``tag``.
A crashed run resumes where it stopped, and the cached maps are reused to
choose the output transformation without retraining. Change ``tag`` whenever
the features or parameters change, or the old cache will be reused.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from scipy import ndimage

__all__ = ["DEFAULT_PARAMS", "lgbm_model", "cached_preds"]

DEFAULT_PARAMS = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 200,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.5,
    "reg_lambda": 1.0,
    "n_jobs": -1,
    "verbose": -1,
}


def cached_preds(cache_dir: str | Path, tag: str, n_splits: int) -> list[np.ndarray]:
    """Load the cached whole-map predictions of every fold as float32."""
    return [
        np.load(Path(cache_dir) / f"{tag}_fold{k}.npy").astype(np.float32) for k in range(n_splits)
    ]


def lgbm_model(
    features: np.ndarray,
    valid: np.ndarray,
    *,
    cache_dir: str | Path,
    tag: str,
    params: dict | None = None,
    neg_per_pos: int = 10,
    chunk: int = 500_000,
    seed: int = 42,
    importances: dict | None = None,
    feature_idx=None,
    neg_min_dist_m: float = 0.0,
    pixel_size_m: float = 100.0,
):
    """Build a ``model(target, k)`` backed by LightGBM.

    ``features`` is the feature-major stack ``(n_features, n_valid)`` whose
    columns follow the valid pixels in row-major order (``valid.ravel()``).
    ``feature_idx`` (optional) selects a subset of its rows, e.g. to drop a
    feature family; only those rows are read from disk.
    ``neg_min_dist_m`` (optional) keeps as negatives only the pixels at least
    that far from a visible fault of the fold (computed from ``target``, so the
    hidden packages are never used). Pixels right next to a fault look like it.
    """
    import lightgbm as lgb

    params = {**DEFAULT_PARAMS, **(params or {})}
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    fidx = None if feature_idx is None else np.asarray(feature_idx, dtype=np.int64)
    idx_valid = np.flatnonzero(valid.ravel())
    n_valid = idx_valid.size
    if features.shape[1] != n_valid:
        raise ValueError(f"features have {features.shape[1]} columns, {n_valid} valid")

    def model(target: np.ndarray, k: int) -> np.ndarray:
        path = cache_dir / f"{tag}_fold{k}.npy"
        if path.exists():
            return np.load(path).astype(np.float32)

        y = target.ravel()[idx_valid]
        pos = np.flatnonzero(y == 1)
        neg = np.flatnonzero(y == 0)
        if neg_min_dist_m > 0:
            d = ndimage.distance_transform_edt(target == 0, sampling=pixel_size_m)
            neg = neg[d.ravel()[idx_valid[neg]] >= neg_min_dist_m]
        rng = np.random.default_rng(seed + k)
        n_neg = min(neg.size, neg_per_pos * pos.size)
        rows = np.sort(np.concatenate([pos, rng.choice(neg, size=n_neg, replace=False)]))

        if fidx is None:
            X = np.ascontiguousarray(features[:, rows].T)
        else:
            X = np.ascontiguousarray(features[np.ix_(fidx, rows)].T)
        clf = lgb.LGBMClassifier(**params, random_state=seed + k)
        clf.fit(X, y[rows])
        del X

        flat = np.full(valid.size, np.nan, dtype=np.float32)
        for a in range(0, n_valid, chunk):
            b = min(a + chunk, n_valid)
            block = features[:, a:b] if fidx is None else features[fidx, a:b]
            Xc = np.ascontiguousarray(block.T)
            flat[idx_valid[a:b]] = clf.predict_proba(Xc)[:, 1]
        # Return exactly what the cache will hold (float16 rounding), so a fresh
        # run and a cached rerun give the same ranking and the same recipe output.
        pred = flat.reshape(valid.shape).astype(np.float16).astype(np.float32)

        # Write to a temporary file and rename it when complete: a crash or a
        # power cut can then never leave a truncated cache file behind.
        tmp = path.with_name(path.name + ".part")
        with open(tmp, "wb") as fh:
            np.save(fh, pred.astype(np.float16))
        os.replace(tmp, path)
        if importances is not None:
            importances[(tag, k)] = clf.booster_.feature_importance("gain")
        return pred

    return model
