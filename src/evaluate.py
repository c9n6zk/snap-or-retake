"""Predictions for a loader of photographs, and the metric they are scored with."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from src.config import autocast, device
from src.loss import to_prediction


TTA = {"none": [()], "hflip": [(), (-1,)], "flips": [(), (-1,), (-2,), (-2, -1)]}


@torch.no_grad()
def predict(model: nn.Module, loader, amp: bool = True, tta: str = "none") -> np.ndarray:
    """Usability in [0, 1] for every photograph of the loader, in order.

    `tta` averages the predictions over mirrored copies of each photograph
    (test-time augmentation): "hflip" the photograph and its left-right mirror,
    "flips" the four combinations of the left-right and top-bottom mirrors.
    Each photograph is still predicted on its own; mirroring changes no pixel
    value, so a mirror is as valid a view of the page as the original, and the
    average cancels part of the noise of one view. Use "flips" only with a
    network trained with flip_vertical.
    """
    dev = device()
    model.to(dev).eval()
    out = []
    for x, *_ in loader:
        x = x.to(dev, non_blocking=True)
        with autocast(dev, amp):
            views = [to_prediction(model(x.flip(dims) if dims else x)) for dims in TTA[tta]]
        out.append(torch.stack(views).mean(0).cpu())
    return torch.cat(out).numpy()


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))
