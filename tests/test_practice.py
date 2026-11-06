"""Tests for the practice runner and the dummy models."""

import numpy as np
import pytest

from gems.baselines import binned_rate_model, distance_prior_model, gradient_magnitude
from gems.folds import hidden_mask, make_fold_plan
from gems.packages import fault_packages, package_table
from gems.practice import load_plan, run_practice


def _plan():
    g = np.zeros((40, 40), dtype=np.float32)
    g[2, 2:6] = 1
    g[2, 32:36] = 1
    g[32, 2:6] = 1
    g[32, 32:38] = 1
    labels = fault_packages(g)
    plan = make_fold_plan(labels, package_table(labels), block_size_px=10, n_splits=2)
    return labels, plan


def test_oracle_scores_one():
    labels, plan = _plan()

    def oracle(target, k):
        return hidden_mask(labels, plan, k).astype(float)

    _, pooled = run_practice(oracle, labels, plan)
    assert pooled == pytest.approx(1.0, abs=1e-6)


def test_model_only_sees_visible_faults():
    labels, plan = _plan()
    seen = {}

    def spy(target, k):
        seen[k] = target.copy()
        return np.zeros(labels.shape)

    run_practice(spy, labels, plan)
    for k in range(2):
        assert seen[k][hidden_mask(labels, plan, k)].sum() == 0
        visible = (labels > 0) & ~hidden_mask(labels, plan, k)
        assert seen[k][visible].all()


def test_zero_prediction_scores_zero():
    labels, plan = _plan()
    _, pooled = run_practice(lambda t, k: np.zeros(labels.shape), labels, plan)
    assert pooled == pytest.approx(0.0, abs=1e-6)


def test_predictions_outside_valid_are_ignored():
    labels, plan = _plan()
    valid = np.ones(labels.shape, dtype=bool)
    valid[:, 20:] = False  # right half cannot be submitted
    table, _ = run_practice(lambda t, k: np.ones(labels.shape), labels, plan, valid=valid)
    table_all, _ = run_practice(lambda t, k: np.ones(labels.shape), labels, plan)
    assert table["fp"].sum() < table_all["fp"].sum()


def test_wrong_shape_raises():
    labels, plan = _plan()
    with pytest.raises(ValueError):
        run_practice(lambda t, k: np.zeros((3, 3)), labels, plan)


def test_load_plan_roundtrip(tmp_path):
    labels, plan = _plan()
    valid = np.ones(labels.shape, dtype=bool)
    path = tmp_path / "plan.npz"
    np.savez_compressed(
        path,
        labels=labels,
        valid=valid,
        package_fold=plan.package_fold,
        package_block=plan.package_block,
        block_size_px=plan.block_size_px,
        n_splits=plan.n_splits,
        seed=42,
    )
    labels2, valid2, plan2 = load_plan(path)
    assert np.array_equal(labels2, labels)
    assert np.array_equal(plan2.package_fold, plan.package_fold)
    assert plan2.block_fold == plan.block_fold


def test_gradient_magnitude_of_a_ramp():
    ramp = np.tile(np.arange(10, dtype=float) * 100.0, (5, 1))  # +100 per 100 m
    g = gradient_magnitude(ramp)
    assert np.allclose(g, 1.0)


def test_gradient_keeps_nan():
    a = np.ones((5, 5))
    a[0, 0] = np.nan
    assert np.isnan(gradient_magnitude(a)[0, 0])


def test_binned_model_learns_where_faults_are():
    feature = np.tile(np.arange(10, dtype=float), (10, 1))  # column index
    valid = np.ones_like(feature, dtype=bool)
    target = np.zeros(feature.shape, dtype=np.uint8)
    target[:, 9] = 1  # faults only in the highest bin
    pred = binned_rate_model(feature, valid, n_bins=10)(target, 0)
    assert pred[:, 9].min() == pytest.approx(1.0)
    assert pred[:, :9].max() == pytest.approx(0.0)


def test_distance_prior_decays():
    target = np.zeros((1, 30), dtype=np.uint8)
    target[0, 0] = 1
    pred = distance_prior_model(scale_m=1000)(target, 0)
    assert pred[0, 0] == pytest.approx(1.0)
    assert pred[0, 10] == pytest.approx(np.exp(-1.0), rel=1e-5)
    assert np.all(np.diff(pred[0]) < 0)
