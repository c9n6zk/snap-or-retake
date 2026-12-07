"""The optimiser's parameter groups and the learning-rate schedule (lab 4)."""
from __future__ import annotations

import math

import torch


def lr_at(step: int, total: int, warmup: float) -> float:
    """Linear warm-up, then a cosine down to zero; a factor on the base learning rate.

    `step` counts optimiser steps (batches), not epochs. The first `warmup`
    fraction of them ramps the factor from almost 0 to 1, so that the first,
    still random updates cannot throw the network far off; the rest follows
    half a cosine from 1 to 0, so that the last epoch makes only small changes
    and the final weights are a settled point rather than a random one.
    """
    w = max(1, int(total * warmup))
    if step < w:
        return (step + 1) / w
    return 0.5 * (1 + math.cos(math.pi * (step - w) / max(1, total - w)))


def vit_depth(name: str, n_blocks: int) -> int:
    """A vision transformer parameter's depth for layer-wise decay: 0 the patch and position embeddings, i + 1 the
    i-th block, n_blocks + 1 the final norm (timm names: ...patch_embed..., ...blocks.<i>..., ...norm...)."""
    if ".blocks." in f".{name}":
        return int(name.split("blocks.")[1].split(".")[0]) + 1
    if any(k in name for k in ("patch_embed", "pos_embed", "cls_token", "reg_token")):
        return 0
    return n_blocks + 1


def param_groups(model: torch.nn.Module, weight_decay: float, lr: float,
                 backbone_lr: float = 1.0, layer_decay: float | None = None) -> list[dict]:
    """Weight decay on weights only, not on biases and norms (lab 4); the head learns at lr,
    the rest (the pretrained backbone) at lr * backbone_lr (lab 6). Frozen parameters are left out.

    Tensors with more than one dimension are convolution kernels and linear
    weight matrices; the one-dimensional ones are biases and the BatchNorm
    scales and shifts. Pulling those towards zero would only fight the
    normalisation, so they get no decay. The new head starts from random
    weights, the backbone from good ones, and large steps would destroy them:
    hence the smaller rate for everything that is not the head.

    `layer_decay` d (vision transformers only, train.layer_decay): layer-wise learning-rate decay as in BEiT and
    the CLIP fine-tuning recipes: the final norm learns at lr * backbone_lr, each block below at d times the one above
    it, the embeddings at d ** (n_blocks + 1); the low layers, the most general ones, move least.
    """
    if layer_decay:
        named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        blocks = {int(n.split("blocks.")[1].split(".")[0]) for n, _ in named if ".blocks." in f".{n}"}
        if not blocks:
            raise ValueError("train.layer_decay: only for a vision transformer (a network with blocks.<i>)")
        depth = max(blocks) + 1
        groups: dict = {}
        for n, p in named:
            if n.startswith(("head.", "aux.")):
                key, rate = ("head", p.ndim > 1), lr
            else:
                d = vit_depth(n, depth)
                key, rate = (d, p.ndim > 1), lr * backbone_lr * layer_decay ** (depth + 1 - d)
            g = groups.setdefault(key, {"params": [], "weight_decay": weight_decay if p.ndim > 1 else 0.0,
                                        "lr": rate})
            g["params"].append(p)
        return list(groups.values())
    groups = []
    for is_head in (False, True):
        ps = [p for n, p in model.named_parameters()
              if p.requires_grad and n.startswith(("head.", "aux.")) == is_head]
        rate = lr if is_head else lr * backbone_lr
        groups += [{"params": [p for p in ps if p.ndim > 1], "weight_decay": weight_decay, "lr": rate},
                   {"params": [p for p in ps if p.ndim <= 1], "weight_decay": 0.0, "lr": rate}]
    return [g for g in groups if g["params"]]            # with freeze: backbone only the head is left
