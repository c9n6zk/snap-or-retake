"""The config, and what every run sets up first: the seed, the device, the mixed precision."""
from __future__ import annotations

import contextlib
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path = ROOT / "configs" / "reference.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def device() -> torch.device:
    """CUDA if there is one, else the Mac GPU (MPS), else the CPU. DL_DEVICE=cpu forces a choice."""
    forced = os.environ.get("DL_DEVICE")
    if forced:
        return torch.device(forced)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def amp_dtype(dev: torch.device, enabled: bool = True):
    """The data type of the mixed-precision forward pass, or None for full precision.

    bfloat16 on a CUDA GPU that has it (Ampere and later) and on the Mac GPU
    (MPS; torch 2.5 or newer, see autocast); float16 on an older CUDA GPU
    (Kaggle's T4 has no bfloat16 units but fast float16 ones); full precision
    on the CPU. The loss is always computed in full precision (src/loss.py).
    """
    if not enabled:
        return None
    if dev.type == "cuda":
        return torch.bfloat16 if torch.cuda.get_device_capability(dev)[0] >= 8 else torch.float16
    if dev.type == "mps":
        return torch.bfloat16
    return None


def autocast(dev: torch.device, enabled: bool = True):
    """The mixed-precision context of a forward pass, by amp_dtype; a no-op in full precision."""
    dtype = amp_dtype(dev, enabled)
    if dtype is None:
        return contextlib.nullcontext()
    try:
        return torch.autocast(dev.type, dtype=dtype)
    except RuntimeError:            # torch 2.4 raises on autocast("mps"): full precision there
        return contextlib.nullcontext()


def grad_scaler(dev: torch.device, enabled: bool = True) -> torch.amp.GradScaler:
    """Loss scaling for float16 training, which underflows without it; disabled (a no-op) for
    bfloat16 and full precision, so that train.py has one code path."""
    return torch.amp.GradScaler("cuda", enabled=amp_dtype(dev, enabled) == torch.float16)
