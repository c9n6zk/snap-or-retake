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


def to_prediction(out: torch.Tensor) -> torch.Tensor:
    """The network's raw output as usability in [0, 1]: the sigmoid, in full precision."""
    return torch.sigmoid(out.float())


def loss_fn(out: torch.Tensor, y: torch.Tensor, w: torch.Tensor | None = None) -> torch.Tensor:
    """MSE of the prediction against the label: the loss is the square of the metric (RMSE).

    With weights (pseudo-labelled photographs count less than real ones), the
    weighted mean of the squared errors, so that the scale of the loss, and of
    the gradient, stays that of the plain mean.
    """
    se = (to_prediction(out) - y) ** 2
    if w is None:
        return se.mean()
    w = w.float()
    return (w * se).sum() / w.sum().clamp_min(1e-8)
