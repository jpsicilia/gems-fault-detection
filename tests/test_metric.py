"""Tests for the distance-weighted Tversky index.

Analytic cases: a vertical fault line of n pixels in a 100 m grid, R = 300 m,
so k(100 m) = 2/3 and k(300 m) = 0.
"""

import numpy as np
import pytest

from gems.metric import distance_weighted_tversky


def line(shape=(20, 30), col=10, rows=None):
    rows = slice(5, 15) if rows is None else rows
    arr = np.zeros(shape)
    arr[rows, col] = 1.0
    return arr


def test_perfect_prediction_scores_one():
    truth = line()
    assert distance_weighted_tversky(truth, truth).score == pytest.approx(1.0)


def test_empty_prediction_scores_zero():
    truth = line()
    res = distance_weighted_tversky(np.zeros_like(truth), truth)
    assert res.score == pytest.approx(0.0)
    assert res.fn == pytest.approx(truth.sum())


def test_one_pixel_shift_scores_two_thirds():
    # TP = n * 2/3, FP = n/3, FN = n/3 -> DTI = (2/3) / (2/3 + 0.2/3 + 0.8/3) = 2/3
    truth = line(col=10)
    pred = line(col=11)
    assert distance_weighted_tversky(pred, truth).score == pytest.approx(2 / 3)


def test_shift_beyond_radius_scores_zero():
    truth = line(col=10)
    pred = line(col=13)  # 300 m away: kernel weight 0
    assert distance_weighted_tversky(pred, truth).score == pytest.approx(0.0)


def test_false_positives_are_penalised_less_than_misses():
    # Exact hit plus an equally long false line far away: TP = n, FP = n, FN = 0
    truth = line(col=10)
    pred = truth + line(col=25)
    assert distance_weighted_tversky(pred, truth).score == pytest.approx(1 / 1.2)


def test_nan_prediction_counts_as_zero():
    truth = line()
    pred = truth.copy()
    pred[0, 0] = np.nan
    assert distance_weighted_tversky(pred, truth).score == pytest.approx(1.0)


def test_rejects_out_of_range_predictions():
    truth = line()
    with pytest.raises(ValueError):
        distance_weighted_tversky(truth * 2, truth)


def test_predictions_on_excluded_known_faults_are_ignored():
    truth = line(col=10)
    known = line(col=20)
    pred = truth + known  # also predicts the known fault exactly
    assert distance_weighted_tversky(pred, truth, exclude=known).score == pytest.approx(1.0)


def test_predictions_next_to_known_faults_are_full_false_positives():
    # A line one pixel beside a known fault, far from any new fault: FP = n, FN = 0
    truth = line(col=10)
    known = line(col=20)
    pred = truth + line(col=21)
    res = distance_weighted_tversky(pred, truth, exclude=known)
    assert res.fp == pytest.approx(truth.sum())
    assert res.score == pytest.approx(1 / 1.2)


@pytest.mark.skip(reason="TODO: copy the example rasters from the challenge page; expected 0.60")
def test_official_worked_example():
    pass
