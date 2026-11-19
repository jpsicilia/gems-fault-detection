"""v7b: a U-Net that sees the relief at 20 m and the bands at 100 m, and scores 100 m cells.

Why the output is at 100 m: the labels, the CV, the recipe and the submission live on
the 100 m grid, and the mapped traces are not more precise than that (the metric
forgives 300 m). The 20 m relief enters through a *stem* that turns the 5 x 5 pixels
of 20 m of each cell (plus a margin) into a learned descriptor of that cell: the
network sees the shape of a scarp and gives one score per cell.

Architecture (a tile of T x T cells = 5T x 5T pixels of 20 m):

- stem at 20 m: three 3 x 3 conv-BN-ReLU (the last dilated by 2), then a 5 x 5 conv
  with stride 5 -> T x T. Footprint of one cell: 13 x 13 pixels of 20 m = 260 m.
- concatenated with the 100 m channels (competition bands, v5a terrain, masks);
- U-Net at 100 m: 4 levels (48, 96, 192, 384 channels), 2 x 2 max-pool down,
  transposed convolutions up, skip connections, dropout before the decoder, and a
  1 x 1 conv to one logit per cell. The last bias starts at the prior (1 %).

Training: focal loss (gamma 2, alpha 0.25: the defaults of torchvision's
``sigmoid_focal_loss``) on the pixels with weight > 0; the non-fault pixels next to a
fault are left out (``ignore_band``), because a trace mapped one cell off would teach
the model that the real scarp is a 0. Tiles are sampled half around a training fault,
half anywhere in the training area, with a random rotation/flip (the 8 symmetries of
the square). AdamW, warm-up, then a constant rate.

Early stopping uses held-out *visible* faults only (``val_mask``): average precision
there, checked every epoch, best epoch kept. Models without a held-out area train a
fixed number of epochs, taken from the others (see notebook 24).

Inference (``predict_map``) is "overlap-tile": tiles of T cells every S cells, and
each cell takes the prediction of the one tile in whose centre S x S square it lies,
at least (T - S) / 2 cells from the tile edge. No averaging of overlaps (the bug of
the reference U-Net was dividing by the wrong count). Optional test-time
augmentation averages the 8 symmetries.

Inputs are int8 (``gems.normalize``) and converted to float on the device.
"""

from __future__ import annotations

import contextlib
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage

from gems.normalize import INT8_SCALE

__all__ = [
    "FACTOR",
    "TrainConfig",
    "Inputs",
    "V7bNet",
    "focal_loss",
    "ignore_band",
    "TileSampler",
    "train_model",
    "predict_map",
    "average_precision",
    "rank01",
]

FACTOR = 5  # pixels of 20 m per cell of 100 m


@dataclass
class TrainConfig:
    tile: int = 96  # cells of 100 m (9.6 km); a multiple of 8
    batch: int = 16
    iters_per_epoch: int = 50
    max_epochs: int = 30
    patience: int = 5
    lr: float = 1e-3
    weight_decay: float = 1e-4
    warmup_iters: int = 50
    pos_frac: float = 0.5
    gamma: float = 2.0
    alpha: float = 0.25
    dropout: float = 0.1
    stem: int = 32
    widths: tuple[int, ...] = (48, 96, 192, 384)
    stride: int = 64  # inference: centre square of each tile
    val_tta: int = 1
    seed: int = 0

    def as_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- data


class Inputs:
    """The two int8 stacks, padded once so that any tile near the border can be cut.

    ``x20``: (C20, 5H, 5W) int8, ``x100``: (C100, H, W) int8. Padding is ``pad``
    cells of zeros on every side (the 100 m stack has a valid-mask channel, so the
    model can tell the padding from real data).
    """

    def __init__(self, x20: np.ndarray, x100: np.ndarray, *, pad: int):
        c20, h20, w20 = x20.shape
        c100, h, w = x100.shape
        if (h20, w20) != (FACTOR * h, FACTOR * w):
            raise ValueError(f"x20 {x20.shape} is not {FACTOR}x x100 {x100.shape}")
        if x20.dtype != np.int8 or x100.dtype != np.int8:
            raise ValueError("inputs must be int8 (gems.normalize.to_int8)")
        self.shape, self.pad, self.c20, self.c100 = (h, w), int(pad), c20, c100
        p, q = self.pad, FACTOR * self.pad
        self.x100 = np.pad(x100, ((0, 0), (p, p), (p, p)))
        self.x20 = np.pad(x20, ((0, 0), (q, q), (q, q)))

    def crop(self, r: int, c: int, t: int) -> tuple[np.ndarray, np.ndarray]:
        """Tile with top-left cell (r, c) in unpadded coordinates (may be negative)."""
        rp, cp = r + self.pad, c + self.pad
        if rp < 0 or cp < 0 or rp + t > self.x100.shape[1] or cp + t > self.x100.shape[2]:
            raise IndexError(f"tile ({r}, {c}) of {t} cells is outside the padding")
        a = self.x100[:, rp : rp + t, cp : cp + t]
        b = self.x20[:, FACTOR * rp : FACTOR * (rp + t), FACTOR * cp : FACTOR * (cp + t)]
        return b, a


def ignore_band(target: np.ndarray, radius_px: int = 1) -> np.ndarray:
    """Non-fault pixels within ``radius_px`` (8-neighbourhood steps) of a fault."""
    t = np.asarray(target) > 0
    if radius_px <= 0:
        return np.zeros_like(t)
    near = ndimage.binary_dilation(t, structure=np.ones((3, 3), bool), iterations=radius_px)
    return near & ~t


def _d4_np(a: np.ndarray, k: int, flip: bool) -> np.ndarray:
    a = np.rot90(a, k, axes=(-2, -1))
    return np.flip(a, axis=-1) if flip else a


class TileSampler:
    """Random training tiles: ``pos_frac`` of them around a training fault pixel
    (jittered by up to a quarter tile), the rest centred anywhere with weight > 0.
    Each tile gets one of the 8 symmetries of the square."""

    def __init__(self, inputs: Inputs, target, weight, *, tile: int, pos_frac: float, seed: int):
        self.inputs, self.t, self.pos_frac = inputs, int(tile), float(pos_frac)
        self.rng = np.random.default_rng(seed)
        self.target = np.asarray(target, dtype=np.float32)
        self.weight = np.asarray(weight, dtype=np.float32)
        h, w = inputs.shape
        if self.target.shape != (h, w) or self.weight.shape != (h, w):
            raise ValueError("target and weight must have the shape of the 100 m grid")
        self.any_idx = np.flatnonzero(self.weight.ravel() > 0)
        self.pos_idx = np.flatnonzero((self.target.ravel() > 0) & (self.weight.ravel() > 0))
        if self.any_idx.size == 0:
            raise ValueError("no pixel to train on")
        p = inputs.pad
        self.target_p = np.pad(self.target, p)
        self.weight_p = np.pad(self.weight, p)

    def batch(self, n: int):
        h, w = self.inputs.shape
        t, p = self.t, self.inputs.pad
        x20 = np.empty((n, self.inputs.c20, FACTOR * t, FACTOR * t), dtype=np.int8)
        x100 = np.empty((n, self.inputs.c100, t, t), dtype=np.int8)
        y = np.empty((n, t, t), dtype=np.float32)
        wt = np.empty((n, t, t), dtype=np.float32)
        for i in range(n):
            use_pos = self.pos_idx.size > 0 and self.rng.random() < self.pos_frac
            idx = self.rng.choice(self.pos_idx if use_pos else self.any_idx)
            rc, cc = divmod(int(idx), w)
            j = self.rng.integers(-(t // 4), t // 4 + 1, size=2)
            r0 = int(np.clip(rc - t // 2 + j[0], -p, h + p - t))
            c0 = int(np.clip(cc - t // 2 + j[1], -p, w + p - t))
            b, a = self.inputs.crop(r0, c0, t)
            k, flip = int(self.rng.integers(4)), bool(self.rng.integers(2))
            x20[i] = _d4_np(b, k, flip)
            x100[i] = _d4_np(a, k, flip)
            y[i] = _d4_np(self.target_p[r0 + p : r0 + p + t, c0 + p : c0 + p + t], k, flip)
            wt[i] = _d4_np(self.weight_p[r0 + p : r0 + p + t, c0 + p : c0 + p + t], k, flip)
        return x20, x100, y, wt


# -------------------------------------------------------------------------- model


def _cbr(cin: int, cout: int, k: int = 3, stride: int = 1, dil: int = 1, pad: int | None = None):
    pad = dil * (k - 1) // 2 if pad is None else pad
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, stride, pad, dilation=dil, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class _Block(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.f = nn.Sequential(_cbr(cin, cout), _cbr(cout, cout))

    def forward(self, x):
        return self.f(x)


class V7bNet(nn.Module):
    """20 m stem + U-Net at 100 m (see the module docstring)."""

    def __init__(
        self,
        c20: int,
        c100: int,
        *,
        stem: int = 32,
        widths=(48, 96, 192, 384),
        dropout: float = 0.1,
        prior: float = 0.01,
    ):
        super().__init__()
        self.stem = nn.Sequential(
            _cbr(c20, 24),
            _cbr(24, 24),
            _cbr(24, stem, dil=2),
            _cbr(stem, stem, k=FACTOR, stride=FACTOR, pad=0),
        )
        self.enc = nn.ModuleList()
        cin = stem + c100
        for w in widths:
            self.enc.append(_Block(cin, w))
            cin = w
        self.drop = nn.Dropout2d(dropout)
        self.up, self.dec = nn.ModuleList(), nn.ModuleList()
        for w_skip, w in zip(widths[-2::-1], widths[:0:-1], strict=True):
            self.up.append(nn.ConvTranspose2d(w, w_skip, 2, stride=2))
            self.dec.append(_Block(2 * w_skip, w_skip))
        self.head = nn.Conv2d(widths[0], 1, 1)
        nn.init.constant_(self.head.bias, float(np.log(prior / (1 - prior))))
        self.levels = len(widths)

    def forward(self, x20: torch.Tensor, x100: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.stem(x20), x100], dim=1)
        skips = []
        for i, blk in enumerate(self.enc):
            x = blk(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = self.drop(skips.pop())
        for up, dec in zip(self.up, self.dec, strict=True):
            x = dec(torch.cat([up(x), skips.pop()], dim=1))
        return self.head(x)[:, 0]


def focal_loss(logits, target, weight, *, gamma: float = 2.0, alpha: float = 0.25):
    """Weighted mean of the sigmoid focal loss (Lin et al. 2017) over pixels with weight > 0."""
    ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p = torch.sigmoid(logits)
    p_t = p * target + (1 - p) * (1 - target)
    a_t = alpha * target + (1 - alpha) * (1 - target)
    loss = a_t * (1 - p_t) ** gamma * ce
    return (loss * weight).sum() / weight.sum().clamp_min(1.0)


# ----------------------------------------------------------------- train / predict


def _amp(enabled: bool):
    """float16 autocast on CUDA; a no-op elsewhere."""
    if not enabled:
        return contextlib.nullcontext()
    return torch.autocast("cuda", dtype=torch.float16)


def _grad_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):  # torch < 2.3
        return torch.cuda.amp.GradScaler(enabled=enabled)


def _to_device(a: np.ndarray, device) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(a)).to(device, non_blocking=True)


def _as_float(x: torch.Tensor) -> torch.Tensor:
    return x.float() / INT8_SCALE


_D4 = [(k, f) for f in (False, True) for k in range(4)]


def _d4_t(x: torch.Tensor, k: int, flip: bool) -> torch.Tensor:
    x = torch.rot90(x, k, dims=(-2, -1))
    return torch.flip(x, dims=(-1,)) if flip else x


def _d4_t_inv(y: torch.Tensor, k: int, flip: bool) -> torch.Tensor:
    y = torch.flip(y, dims=(-1,)) if flip else y
    return torch.rot90(y, -k, dims=(-2, -1))


@torch.no_grad()
def predict_map(
    model: V7bNet,
    inputs: Inputs,
    *,
    tile: int = 96,
    stride: int = 64,
    tta: int = 8,
    batch: int = 32,
    region: np.ndarray | None = None,
    device="cpu",
) -> np.ndarray:
    """Probability per cell (float32); NaN where ``region`` (if given) is False.

    Overlap-tile: each cell comes from the centre S x S square of exactly one tile.
    ``tta`` in {1, 2, 4, 8}: how many of the 8 symmetries are averaged.
    """
    h, w = inputs.shape
    m = (tile - stride) // 2
    if (tile - stride) % 2 or m < 0 or m + stride > tile:
        raise ValueError("tile - stride must be even and non-negative")
    if inputs.pad < tile:
        raise ValueError("inputs.pad must be at least the tile size")
    model.eval()
    out = np.full((h, w), np.nan, dtype=np.float32)
    origins = [
        (r0, c0)
        for r0 in range(0, h, stride)
        for c0 in range(0, w, stride)
        if region is None or region[r0 : r0 + stride, c0 : c0 + stride].any()
    ]
    syms = _D4[: max(1, int(tta))]
    use_amp = torch.device(device).type == "cuda"
    for a in range(0, len(origins), batch):
        chunk = origins[a : a + batch]
        tiles = [inputs.crop(r0 - m, c0 - m, tile) for r0, c0 in chunk]
        x20 = _as_float(_to_device(np.stack([t[0] for t in tiles]), device))
        x100 = _as_float(_to_device(np.stack([t[1] for t in tiles]), device))
        acc = torch.zeros((len(chunk), tile, tile), device=device)
        for k, f in syms:
            with _amp(use_amp):
                y = model(_d4_t(x20, k, f), _d4_t(x100, k, f))
            acc += _d4_t_inv(torch.sigmoid(y.float()), k, f)
        acc = (acc / len(syms)).cpu().numpy()
        for (r0, c0), p in zip(chunk, acc, strict=True):
            r1, c1 = min(r0 + stride, h), min(c0 + stride, w)
            out[r0:r1, c0:c1] = p[m : m + r1 - r0, m : m + c1 - c0]
    if region is not None:
        out[~region] = np.nan
    return out


def average_precision(scores: np.ndarray, y: np.ndarray) -> float:
    """Average precision (area under the precision-recall curve); NaN without positives."""
    from sklearn.metrics import average_precision_score

    y = np.asarray(y) > 0
    if not y.any():
        return float("nan")
    return float(average_precision_score(y, np.asarray(scores, dtype=np.float64)))


def train_model(
    inputs: Inputs,
    target: np.ndarray,
    weight: np.ndarray,
    cfg: TrainConfig,
    *,
    val_mask: np.ndarray | None = None,
    val_target: np.ndarray | None = None,
    epochs: int | None = None,
    device="cpu",
    log=print,
):
    """Train one ``V7bNet``.

    With ``val_mask`` (and ``val_target``), stop early on the average precision of
    ``val_target`` inside ``val_mask`` and keep the best epoch. With ``epochs``,
    train exactly that many. Returns ``(model, history, best_epoch)``; ``history``
    is a list of dicts (epoch, loss, val_ap, seconds).
    """
    if (val_mask is None) == (epochs is None):
        raise ValueError("give either val_mask (early stopping) or epochs (fixed), not both")
    if val_mask is not None and not (np.asarray(val_target)[val_mask] > 0).any():
        raise ValueError("val_mask holds no fault: early stopping would have nothing to measure")
    torch.manual_seed(cfg.seed)
    device = torch.device(device)
    use_amp = device.type == "cuda"
    if use_amp:
        torch.backends.cudnn.benchmark = True
    model = V7bNet(
        inputs.c20, inputs.c100, stem=cfg.stem, widths=cfg.widths, dropout=cfg.dropout
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1.0, (i + 1) / max(1, cfg.warmup_iters))
    )
    scaler = _grad_scaler(use_amp)
    sampler = TileSampler(
        inputs, target, weight, tile=cfg.tile, pos_frac=cfg.pos_frac, seed=cfg.seed
    )
    n_epochs = cfg.max_epochs if epochs is None else int(epochs)
    history, best_ap, best_epoch, best_state, since = [], -np.inf, 0, None, 0
    for epoch in range(1, n_epochs + 1):
        t0 = time.time()
        model.train()
        losses = []
        for _ in range(cfg.iters_per_epoch):
            b20, b100, y, wt = sampler.batch(cfg.batch)
            x20, x100 = _as_float(_to_device(b20, device)), _as_float(_to_device(b100, device))
            y, wt = _to_device(y, device), _to_device(wt, device)
            with _amp(use_amp):
                logits = model(x20, x100)
            loss = focal_loss(logits.float(), y, wt, gamma=cfg.gamma, alpha=cfg.alpha)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(float(loss.detach()))
        row = {"epoch": epoch, "loss": float(np.mean(losses)), "val_ap": float("nan")}
        if val_mask is not None:
            p = predict_map(
                model,
                inputs,
                tile=cfg.tile,
                stride=cfg.stride,
                tta=cfg.val_tta,
                region=val_mask,
                device=device,
            )
            row["val_ap"] = average_precision(p[val_mask], val_target[val_mask])
            if row["val_ap"] > best_ap:
                best_ap, best_epoch, since = row["val_ap"], epoch, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                since += 1
        row["seconds"] = time.time() - t0
        history.append(row)
        log(
            f"  epoch {epoch:2d}  loss {row['loss']:.4f}  val AP {row['val_ap']:.4f}  "
            f"({row['seconds']:.0f} s)"
        )
        if val_mask is not None and since >= cfg.patience:
            break
    if val_mask is not None and best_state is not None:
        model.load_state_dict(best_state)
    else:
        best_epoch = n_epochs
    model.eval()
    return model, history, best_epoch


def rank01(pred: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Average ranks of ``pred`` over ``valid``, scaled to (0, 1]; NaN outside.

    Used to blend two models whose probabilities live on different scales: the
    recipe only looks at the order of the scores.
    """
    from scipy.stats import rankdata

    out = np.full(pred.shape, np.nan, dtype=np.float32)
    v = np.nan_to_num(np.asarray(pred, dtype=np.float64)[valid], nan=-np.inf)
    out[valid] = (rankdata(v, method="average") / v.size).astype(np.float32)
    return out
