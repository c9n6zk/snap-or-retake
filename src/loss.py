"""The loss, and how the network's output becomes a prediction: one pair, kept in one file.

The network returns a raw number (a logit). `to_prediction` maps it into
[0, 1], the range of the label; `loss_fn` scores that prediction. Training
(train.py), the checks (scripts/sanity.py) and prediction (src/evaluate.py,
hence predict.py) all use these two, so if you change what the output means
(another activation, classes instead of a number, ...), change both here and
every part of the pipeline follows. Changing one without the other trains a
model whose predictions mean something else than what it was trained for,
and nothing raises an error.
"""
from __future__ import annotations

import torch


def centers(k: int, device=None) -> torch.Tensor:
    """The k bin centres of a distribution head (model.bins), evenly from 0 to 1."""
    return torch.linspace(0.0, 1.0, k, device=device)


def to_prediction(out: torch.Tensor) -> torch.Tensor:
    """The network's raw output as usability in [0, 1], in full precision: the sigmoid of one logit, or, from a
    distribution head (model.bins, k logits per photograph), the expected value of the softmax over the bins."""
    out = out.float()
    if out.ndim == 2:
        return (torch.softmax(out, 1) * centers(out.shape[1], out.device)).sum(1)
    return torch.sigmoid(out)


def two_hot(y: torch.Tensor, k: int) -> torch.Tensor:
    """The label as a distribution over k bins: split between the two nearest centres so that its mean is exactly
    the label (0 and 1 included)."""
    pos = y.float().clamp(0, 1) * (k - 1)
    lo = pos.floor().long().clamp(max=k - 2)
    frac = (pos - lo.float()).unsqueeze(1)
    q = torch.zeros(y.shape[0], k, device=y.device)
    q.scatter_(1, lo.unsqueeze(1), 1 - frac)
    q.scatter_add_(1, (lo + 1).unsqueeze(1), frac)
    return q


def loss_fn(out: torch.Tensor, y: torch.Tensor, w: torch.Tensor | None = None, kind: str = "mse") -> torch.Tensor:
    """MSE of the prediction against the label: the loss is the square of the metric (RMSE).

    With weights (pseudo-labelled photographs count less than real ones), the
    weighted mean of the squared errors, so that the scale of the loss, and of
    the gradient, stays that of the plain mean.

    kind "dist" (with model.bins): cross-entropy of the bins against the two-hot label (see below).

    kind "bce" (train.loss): binary cross-entropy of the logit against the label as a soft target. Its
    minimum is also at the prediction equal to the expected label, so it estimates the same thing as MSE,
    but its gradient on the logit is (prediction - label), while MSE's is 2 (prediction - label) p (1 - p),
    which fades near 0 and 1: the photographs the model is most wrong about at the ends of the scale
    (labels below 0.2 predicted 0.19 too high) push it harder. The prediction is the same sigmoid.
    """
    if kind == "bce":
        e = torch.nn.functional.binary_cross_entropy_with_logits(out.float(), y.float(), reduction="none")
    elif kind == "dist":
        # a distribution head (model.bins): cross-entropy against the two-hot label. Its minimum is the
        # expected two-hot label, whose mean is the expected label, so the prediction still estimates what
        # the RMSE wants; classification losses on binned targets ("Stop Regressing", Farebrother et al. 2024)
        e = -(two_hot(y, out.shape[1]) * torch.log_softmax(out.float(), 1)).sum(1)
    elif kind == "mse":
        e = (to_prediction(out) - y) ** 2
    else:
        raise ValueError(f"unknown train.loss {kind!r}: mse, bce or dist")
    if w is None:
        return e.mean()
    w = w.float()
    return (w * e).sum() / w.sum().clamp_min(1e-8)


def rank_loss(out: torch.Tensor, y: torch.Tensor, margin: float = 0.02) -> torch.Tensor:
    """train.rank_weight: a pairwise ranking loss within the batch, beside the main loss: for every two photographs whose
    labels differ by more than `margin`, a logistic loss on the difference of their logits in the labels' order (the
    rank terms of the NTIRE quality-assessment winners); the logit's scale stays the main loss's to set."""
    z, y = out.float(), y.float()
    dy, dz = y[:, None] - y[None, :], z[:, None] - z[None, :]
    m = dy.abs() > margin
    if not m.any():
        return z.new_zeros(())
    return torch.nn.functional.softplus(-torch.sign(dy) * dz)[m].mean()
