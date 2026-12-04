"""Predictions for a loader of photographs, and the metric they are scored with."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from src.config import autocast, device
from src.data import mirror, to_device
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
        x = to_device(x, dev)
        with autocast(dev, amp):
            views = [to_prediction(model(mirror(x, dims) if dims else x)) for dims in TTA[tta]]
        out.append(torch.stack(views).mean(0).cpu())
    return torch.cat(out).numpy()


def predict_sizes(model: nn.Module, cfg: dict, split: str, image_ids, sizes, amp: bool = True,
                  tta: str = "none", batch_size: int = 16, num_workers: int = 4) -> np.ndarray:
    """The mean of the predictions at several input sizes (the long side of the canvas), each with
    `tta`: multi-scale test-time augmentation. The photograph is letterboxed again at every size, so
    the network sees the same page at slightly different scales, and the mean cancels part of the
    noise of one scale. Each photograph is still predicted on its own."""
    from torch.utils.data import DataLoader

    from src.data import photos
    out = []
    for size in sizes:
        c = {**cfg, "data": {**cfg["data"], "image_size": int(size)}}
        dl = DataLoader(photos(c, split, image_ids), batch_size=batch_size, num_workers=num_workers)
        out.append(predict(model, dl, amp, tta))
    return np.mean(out, axis=0)


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))
