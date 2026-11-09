"""Tests for the feature stack, the LightGBM model and the transformations."""

import numpy as np
import pytest

from gems.featurize import (
    build_feature_stack,
    load_feature_stack,
    nan_box_mean,
    nan_box_std,
)
from gems.transforms import (
    mass_near_known,
    prior_correct,
    suppress_near,
    top_fraction,
)


def test_box_mean_of_constant_is_constant_and_ignores_nan():
    a = np.full((9, 9), 3.0, dtype=np.float32)
    a[4, 4] = np.nan
    m = nan_box_mean(a, 1)
    assert np.allclose(m, 3.0)


def test_box_mean_is_nan_only_where_the_box_is_empty():
    a = np.full((9, 9), np.nan, dtype=np.float32)
    a[0, 0] = 1.0
    m = nan_box_mean(a, 1)
    assert m[1, 1] == pytest.approx(1.0)
    assert np.isnan(m[8, 8])


def test_box_std_of_constant_is_zero():
    a = np.full((7, 7), 5.0, dtype=np.float32)
    assert np.allclose(nan_box_std(a, 2), 0.0, atol=1e-5)


def test_box_std_keeps_small_variance_on_large_values():
    """Band ~5e4 with local std 1: float32 E[x^2] - E[x]^2 would lose it."""
    rng = np.random.default_rng(0)
    a = (5e4 + rng.normal(size=(60, 60))).astype(np.float32)
    sd = nan_box_std(a, 5)
    assert np.median(sd[10:-10, 10:-10]) == pytest.approx(1.0, rel=0.15)


def test_feature_stack_shape_and_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    bands = rng.normal(size=(2, 20, 30)).astype(np.float32)
    valid = np.ones((20, 30), dtype=bool)
    valid[:5] = False
    bands[:, ~valid] = np.nan
    path = tmp_path / "stack.npy"
    X, names = build_feature_stack(bands, ["a", "b"], valid, path)
    assert X.shape == (12, int(valid.sum()))  # 6 features x 2 bands
    assert names[0] == "a__raw" and names[6] == "b__raw"
    assert np.allclose(X[0], bands[0][valid])  # raw values in row-major order
    X2, names2 = load_feature_stack(path)
    assert names2 == names
    assert np.array_equal(np.asarray(X2), np.asarray(X))


def test_top_fraction_keeps_the_highest_pixels():
    pred = np.arange(100, dtype=np.float32).reshape(10, 10)
    valid = np.ones((10, 10), dtype=bool)
    out = top_fraction(pred, valid, 0.1)
    assert out.sum() == 10
    assert out[9].all()  # the last row holds the 10 highest values


def test_top_fraction_respects_valid_area():
    pred = np.ones((4, 4), dtype=np.float32)
    valid = np.zeros((4, 4), dtype=bool)
    valid[:2] = True
    out = top_fraction(pred, valid, 0.5)
    assert np.isnan(out[2:]).all()


def test_top_fraction_budget_ignores_known_faults():
    pred = np.zeros((10, 10), dtype=np.float32)
    pred[0, :] = 1.0  # known faults: highest values
    pred[5, :5] = 0.5  # the pixels we want to keep
    target = np.zeros((10, 10), dtype=np.uint8)
    target[0, :] = 1
    valid = np.ones((10, 10), dtype=bool)
    out = top_fraction(pred, valid, 5 / 90, among=valid & (target == 0))
    assert out[5, :5].all()  # the budget was not eaten by the known faults


def test_top_fraction_never_switches_suppressed_pixels_back_on():
    pred = np.zeros((10, 10), dtype=np.float32)
    pred[0, :3] = 0.9  # only 3 % of pixels above 0
    valid = np.ones((10, 10), dtype=bool)
    out = top_fraction(pred, valid, 0.2)  # 20 % asked: threshold falls to 0
    assert out.sum() == 3


def test_suppress_near_known_faults():
    pred = np.ones((1, 20), dtype=np.float32)
    target = np.zeros((1, 20), dtype=np.uint8)
    target[0, 0] = 1
    out = suppress_near(pred, target, 300)
    assert out[0, :3].sum() == 0  # 0, 100, 200 m
    assert out[0, 3:].all()  # 300 m and beyond stay
    assert np.array_equal(suppress_near(pred, target, 0), pred)


def test_prior_correct_shrinks_odds():
    p = np.array([0.5, 0.0, 1.0], dtype=np.float32)
    out = prior_correct(p, 0.1)
    assert out[0] == pytest.approx(0.1 / 1.1, rel=1e-5)
    assert out[1] == pytest.approx(0.0)
    assert out[2] > 0.99


def test_mass_near_known():
    target = np.zeros((1, 40), dtype=np.uint8)
    target[0, 0] = 1
    valid = np.ones((1, 40), dtype=bool)
    pred = np.zeros((1, 40), dtype=np.float32)
    pred[0, 1:5] = 1.0  # all mass within 500 m
    r = mass_near_known(pred, target, valid, d_m=1000)
    assert r["mass_share"] == pytest.approx(1.0)
    assert r["area_share"] == pytest.approx(9 / 39)


def test_lgbm_learns_a_simple_signal(tmp_path):
    pytest.importorskip("lightgbm")
    from gems.lgbm import cached_preds, lgbm_model

    rng = np.random.default_rng(1)
    h, w = 40, 40
    valid = np.ones((h, w), dtype=bool)
    signal = rng.normal(size=(h, w)).astype(np.float32)
    target = (signal > 1.5).astype(np.uint8)  # faults where the signal is high
    noise = rng.normal(size=(h, w)).astype(np.float32)
    X = np.stack([signal.ravel(), noise.ravel()])
    imp = {}
    model = lgbm_model(
        X,
        valid,
        cache_dir=tmp_path,
        tag="t",
        params={"n_estimators": 30, "min_child_samples": 5, "num_leaves": 7},
        importances=imp,
    )
    pred = model(target, 0)
    assert pred.shape == (h, w)
    assert pred[target == 1].mean() > pred[target == 0].mean() + 0.3
    assert imp[("t", 0)][0] > imp[("t", 0)][1]  # signal beats noise
    again = model(target, 0)  # second call reads the cache
    assert np.allclose(again, pred, atol=1e-3)
    assert len(cached_preds(tmp_path, "t", 1)) == 1
