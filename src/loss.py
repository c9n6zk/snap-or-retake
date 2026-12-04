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


def loss_fn(out: torch.Tensor, y: torch.Tensor, w: torch.Tensor | None = None, kind: str = "mse") -> torch.Tensor:
    """MSE of the prediction against the label: the loss is the square of the metric (RMSE).

    With weights (pseudo-labelled photographs count less than real ones), the
    weighted mean of the squared errors, so that the scale of the loss, and of
    the gradient, stays that of the plain mean.

    kind "bce" (train.loss): binary cross-entropy of the logit against the label as a soft target. Its
    minimum is also at the prediction equal to the expected label, so it estimates the same thing as MSE,
    but its gradient on the logit is (prediction - label), while MSE's is 2 (prediction - label) p (1 - p),
    which fades near 0 and 1: the photographs the model is most wrong about at the ends of the scale
    (labels below 0.2 predicted 0.19 too high) push it harder. The prediction is the same sigmoid.
    """
    if kind == "bce":
        e = torch.nn.functional.binary_cross_entropy_with_logits(out.float(), y.float(), reduction="none")
    elif kind == "mse":
        e = (to_prediction(out) - y) ** 2
    else:
        raise ValueError(f"unknown train.loss {kind!r}: mse or bce")
    if w is None:
        return e.mean()
    w = w.float()
    return (w * e).sum() / w.sum().clamp_min(1e-8)
