"""Tests for the frozen recipe and the feature subset of the LightGBM model."""

import numpy as np
import pytest
from scipy.spatial import cKDTree

from gems.recipe import apply_recipe


def _lit_points(m):
    r, c = np.nonzero(np.nan_to_num(m) > 0.5)
    return np.column_stack([r, c]) * 100.0


def test_recipe_respects_suppression_spacing_and_budget():
    rng = np.random.default_rng(0)
    pred = rng.uniform(size=(80, 80)).astype(np.float32)
    valid = np.ones((80, 80), dtype=bool)
    known = np.zeros((80, 80), dtype=np.uint8)
    known[40, 10:30] = 1
    out = apply_recipe(pred, known, valid, frac=0.02)
    pts = _lit_points(out)
    # budget: 2 % of the non-known pixels
    assert len(pts) == round(0.02 * (valid.sum() - known.sum()))
    # spacing >= 300 m
    d = cKDTree(pts).query(pts, k=2)[0][:, 1]
    assert d.min() >= 300 - 1e-6
    # nothing lit within 1000 m of a known fault
    kr, kc = np.nonzero(known)
    dk = cKDTree(np.column_stack([kr, kc]) * 100.0).query(pts)[0]
    assert dk.min() >= 1000 - 1e-6


def test_recipe_uses_only_scored_pixels():
    pred = np.ones((40, 40), dtype=np.float32)
    valid = np.ones((40, 40), dtype=bool)
    known = np.zeros((40, 40), dtype=np.uint8)
    scored = np.zeros((40, 40), dtype=bool)
    scored[:, :20] = True
    out = apply_recipe(pred, known, valid, scored=scored, frac=0.05, r_m=0)
    assert np.nansum(out[:, 20:]) == 0
    assert np.nansum(out) > 0


def test_recipe_is_nan_outside_valid():
    pred = np.ones((10, 10), dtype=np.float32)
    valid = np.ones((10, 10), dtype=bool)
    valid[0] = False
    out = apply_recipe(pred, np.zeros((10, 10), np.uint8), valid, frac=0.1, r_m=0)
    assert np.isnan(out[0]).all()


def test_lgbm_feature_subset(tmp_path):
    pytest.importorskip("lightgbm")
    from gems.lgbm import lgbm_model

    rng = np.random.default_rng(1)
    h, w = 40, 40
    valid = np.ones((h, w), dtype=bool)
    signal = rng.normal(size=(h, w)).astype(np.float32)
    target = (signal > 1.5).astype(np.uint8)
    noise = rng.normal(size=(h, w)).astype(np.float32)
    X = np.stack([noise.ravel(), signal.ravel(), noise.ravel() * 2])
    imp = {}
    model = lgbm_model(
        X,
        valid,
        cache_dir=tmp_path,
        tag="sub",
        params={"n_estimators": 30, "min_child_samples": 5, "num_leaves": 7},
        importances=imp,
        feature_idx=[1, 2],  # drop row 0
    )
    pred = model(target, 0)
    assert len(imp[("sub", 0)]) == 2  # only the selected rows were used
    assert pred[target == 1].mean() > pred[target == 0].mean() + 0.3


def test_lgbm_negatives_far_from_visible_faults(tmp_path, monkeypatch):
    pytest.importorskip("lightgbm")
    import lightgbm as lgb

    from gems.lgbm import lgbm_model

    seen = {}
    real_fit = lgb.LGBMClassifier.fit

    def spy_fit(self, X, y, *a, **k):
        seen["X"], seen["y"] = X.copy(), y.copy()
        return real_fit(self, X, y, *a, **k)

    monkeypatch.setattr(lgb.LGBMClassifier, "fit", spy_fit)
    h, w = 30, 30
    valid = np.ones((h, w), dtype=bool)
    target = np.zeros((h, w), dtype=np.uint8)
    target[15, 5:25] = 1
    flat = np.arange(h * w, dtype=np.float32)  # feature = pixel index, to locate rows
    X = np.stack([flat, flat])
    model = lgbm_model(
        X,
        valid,
        cache_dir=tmp_path,
        tag="neg",
        params={"n_estimators": 5, "min_child_samples": 2, "num_leaves": 3},
        neg_min_dist_m=300,
        neg_per_pos=1000,  # take every eligible negative
    )
    model(target, 0)
    from scipy import ndimage

    d = ndimage.distance_transform_edt(target == 0, sampling=100.0).ravel()
    neg_idx = seen["X"][seen["y"] == 0, 0].astype(int)
    assert d[neg_idx].min() >= 300  # no negative within 300 m of a visible fault
    assert len(neg_idx) == int((d >= 300).sum())  # and every eligible one is used
