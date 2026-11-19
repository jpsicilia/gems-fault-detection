"""Tests for the v7b U-Net (run on CPU; skipped where torch is not installed)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from gems.normalize import INT8_SCALE  # noqa: E402
from gems.unet import (  # noqa: E402
    FACTOR,
    Inputs,
    TileSampler,
    TrainConfig,
    V7bNet,
    average_precision,
    focal_loss,
    ignore_band,
    predict_map,
    rank01,
    train_model,
)


def _inputs(h=40, w=56, c20=2, c100=3, seed=0, pad=16):
    rng = np.random.default_rng(seed)
    x20 = rng.integers(-60, 60, size=(c20, FACTOR * h, FACTOR * w)).astype(np.int8)
    x100 = rng.integers(-60, 60, size=(c100, h, w)).astype(np.int8)
    return Inputs(x20, x100, pad=pad)


def test_forward_shape_and_prior():
    net = V7bNet(2, 3, widths=(8, 16, 32, 64)).eval()
    x20 = torch.zeros(2, 2, FACTOR * 16, FACTOR * 16)
    x100 = torch.zeros(2, 3, 16, 16)
    y = net(x20, x100)
    assert y.shape == (2, 16, 16)
    assert torch.sigmoid(y).mean().item() < 0.2  # starts near the 1 % prior


def test_stem_is_aligned_with_the_cells():
    torch.manual_seed(0)
    net = V7bNet(1, 1, widths=(8, 16, 32, 64)).eval()
    x20 = torch.zeros(1, 1, FACTOR * 16, FACTOR * 16)
    base = net.stem(x20)
    r, c = 7, 9  # perturb the 5 x 5 pixels of 20 m of cell (7, 9)
    x20[0, 0, FACTOR * r : FACTOR * (r + 1), FACTOR * c : FACTOR * (c + 1)] = 3.0
    diff = (net.stem(x20) - base).abs().sum(dim=1)[0]
    changed = torch.nonzero(diff > 1e-6)
    assert diff[r, c] > 0
    assert (changed[:, 0] - r).abs().max() <= 1 and (changed[:, 1] - c).abs().max() <= 1


class _Echo(torch.nn.Module):
    """Logit = first 100 m channel: equivariant, so any tiling or TTA error shows."""

    def forward(self, x20, x100):
        return x100[:, 0] * 1.0


def test_overlap_tile_prediction_is_exact():
    inp = _inputs(h=50, w=70, pad=24)
    want = 1 / (1 + np.exp(-inp.x100[0, 24:-24, 24:-24].astype(np.float32) / INT8_SCALE))
    for tta in (1, 8):
        got = predict_map(_Echo(), inp, tile=24, stride=16, tta=tta, batch=7)
        assert np.allclose(got, want, atol=1e-6), tta
    region = np.zeros((50, 70), bool)
    region[10:20, 30:40] = True
    got = predict_map(_Echo(), inp, tile=24, stride=16, tta=1, region=region)
    assert np.isnan(got[~region]).all() and np.allclose(got[region], want[region], atol=1e-6)
    with pytest.raises(ValueError):
        predict_map(_Echo(), inp, tile=24, stride=15)


def test_sampler_keeps_inputs_and_labels_together():
    h, w = 40, 56
    rng = np.random.default_rng(1)
    target = (rng.random((h, w)) < 0.05).astype(np.float32)
    x100 = np.stack([(target * 100).astype(np.int8), np.zeros((h, w), np.int8)])
    x20 = np.repeat(np.repeat(x100[:1], FACTOR, axis=1), FACTOR, axis=2)
    inp = Inputs(x20, x100, pad=16)
    weight = np.ones((h, w), np.float32)
    weight[:, :5] = 0
    s = TileSampler(inp, target, weight, tile=16, pos_frac=0.5, seed=0)
    b20, b100, y, wt = s.batch(32)
    assert b20.shape == (32, 1, FACTOR * 16, FACTOR * 16) and b100.shape == (32, 2, 16, 16)
    assert np.array_equal(b100[:, 0] > 0, y > 0)  # same symmetry applied to both
    coarse = b20[:, 0].reshape(32, 16, FACTOR, 16, FACTOR).max(axis=(2, 4))
    assert np.array_equal(coarse > 0, y > 0)  # 20 m stays nested in 100 m
    assert y.sum() > 0 and set(np.unique(wt)) <= {0.0, 1.0}


def test_focal_loss_reduces_to_weighted_bce():
    logits = torch.tensor([[-2.0, 0.5, 3.0]])
    y = torch.tensor([[0.0, 1.0, 1.0]])
    wt = torch.tensor([[1.0, 0.0, 1.0]])
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none")
    want = (bce * wt).sum() / wt.sum() * 0.5
    got = focal_loss(logits, y, wt, gamma=0.0, alpha=0.5)
    assert torch.isclose(got, want)


def test_ignore_band_and_rank01():
    t = np.zeros((7, 7))
    t[3, 3] = 1
    band = ignore_band(t, 1)
    assert band.sum() == 8 and not band[3, 3]
    p = np.array([[0.1, 0.5], [0.5, np.nan]])
    valid = np.array([[True, True], [True, False]])
    r = rank01(p, valid)
    assert r[0, 0] < r[0, 1] == r[1, 0] and np.isnan(r[1, 1])
    assert average_precision(np.array([0.9, 0.1]), np.array([1, 0])) == 1.0
    assert np.isnan(average_precision(np.array([0.9, 0.1]), np.array([0, 0])))


def test_training_learns_a_line_and_stops_early():
    """Faults are where the 20 m relief has a step: the model must find them."""
    h, w = 48, 64
    rng = np.random.default_rng(3)
    target = np.zeros((h, w), np.float32)
    x20 = rng.normal(0, 8, size=(1, FACTOR * h, FACTOR * w))
    for r in rng.choice(np.arange(4, h - 4), size=6, replace=False):
        target[r, 8:56] = 1
        x20[0, FACTOR * r + 2, FACTOR * 8 : FACTOR * 56] += 90  # a sharp line at 20 m
    x100 = np.stack([np.full((h, w), 36), np.zeros((h, w))])  # valid mask + an empty band
    inp = Inputs(x20.clip(-127, 127).astype(np.int8), x100.astype(np.int8), pad=16)
    cfg = TrainConfig(
        tile=16,
        batch=8,
        iters_per_epoch=15,
        max_epochs=6,
        patience=3,
        lr=3e-3,
        warmup_iters=5,
        stem=8,
        widths=(8, 16, 32, 32),
        stride=8,
    )
    left = np.zeros((h, w), bool)
    left[:, : w // 2] = True
    weight = (~left & ~ignore_band(target)).astype(np.float32)  # train on the right half
    val = left & ~ignore_band(target)
    model, hist, best = train_model(
        inp, target, weight, cfg, val_mask=val, val_target=target, log=lambda *_: None
    )
    assert 1 <= best <= len(hist) <= 6
    p = predict_map(model, inp, tile=16, stride=8, tta=1)
    ap = average_precision(p[val], target[val])
    assert ap > 3 * target[val].mean()  # far better than chance on the unseen half
    _, hist2, best2 = train_model(inp, target, weight, cfg, epochs=2, log=lambda *_: None)
    assert len(hist2) == 2 and best2 == 2
    with pytest.raises(ValueError):
        train_model(inp, target, weight, cfg, log=lambda *_: None)
