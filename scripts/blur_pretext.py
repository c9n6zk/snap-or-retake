"""Motion blur ranking: a pre-training task for the backbone that reads no label (row 76).

    python scripts/blur_pretext.py --config configs/<name>.yaml --out data/work/pretext/<name>.pt [--epochs 3]

The label is mostly motion blur: walking while shooting cost 0.53 of it on average, dim light, shadow and a 47 degree
angle nothing (practices/001.md, section 3). Every rectified sheet of the config's cache, training and test alike (the
rules allow the unlabelled test pixels for pre-training; no label of either set is read), is blurred twice along one
random direction, by two lengths L1 < L2, and the network learns which of the two is the sharper one: a logistic loss
on the difference of its outputs for the pair (RankIQA, Liu et al. 2017; synthetic distortions with known degrees as in
CONTRIQUE and DB-CNN). The blur is applied to the 1024 x 1448 sheet, before the canvas resize, as a phone's would be
before the resize; a pair shares its mirror and shift, so the only difference within it is the blur.

The checkpoint holds the whole network; `model.init` in a training config (src/train.py) starts a fine-tuning run from
it, the head left out. Since nothing here reads a label or a fold, one pre-trained network serves all four folds and
the all-data run without leaking anything into the out-of-fold score.
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from src.config import autocast, device, grad_scaler, load_config, seed_everything
from src.data import cache_path, canvas, place, test_table, train_table, worker_init
from src.model import build_model
from src.optim import lr_at, param_groups


def motion_kernel(length: float, angle: float, ss: int = 4) -> np.ndarray | None:
    """A linear motion blur of `length` px along `angle` (radians), drawn anti-aliased at `ss` times the resolution
    and area-averaged down, normalised to sum 1; None below half a pixel."""
    if length < 0.5:
        return None
    n = int(math.ceil(length)) // 2 * 2 + 3                      # odd, a pixel of room on each side
    big = np.zeros((n * ss, n * ss), np.float32)
    c = (n * ss - 1) / 2
    dx, dy = math.cos(angle) * length * ss / 2, math.sin(angle) * length * ss / 2
    cv2.line(big, (round(c - dx), round(c - dy)), (round(c + dx), round(c + dy)), 1.0, thickness=ss, lineType=cv2.LINE_AA)
    k = cv2.resize(big, (n, n), interpolation=cv2.INTER_AREA)
    return k / k.sum()


def blur(im: np.ndarray, length: float, angle: float) -> np.ndarray:
    k = motion_kernel(length, angle)
    return im if k is None else cv2.filter2D(im, -1, k, borderType=cv2.BORDER_REFLECT)


class Pairs(Dataset):
    """Each sheet as a pair (less blurred, more blurred) on the config's canvas, mirrored and shifted alike."""

    def __init__(self, paths, H: int, W: int, lmax: float, max_shift: int, gap=(0.1, 0.5)):
        self.paths, self.H, self.W, self.lmax, self.max_shift, self.gap = list(paths), H, W, lmax, max_shift, gap

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        im = cv2.imread(str(self.paths[i]), cv2.IMREAD_GRAYSCALE)
        r = np.random
        l1 = r.uniform(0.0, (1 - self.gap[1]) * self.lmax)
        l2 = l1 + r.uniform(*self.gap) * self.lmax
        ang = r.uniform(0.0, math.pi)
        a, b = (place(blur(im, ln, ang), self.H, self.W) for ln in (l1, l2))
        if r.rand() < 0.5:
            a, b = a[:, ::-1], b[:, ::-1]
        s = self.max_shift
        if s:
            dy, dx = r.randint(0, 2 * s + 1, size=2)
            a, b = (np.pad(x, s, constant_values=128)[dy:dy + self.H, dx:dx + self.W] for x in (a, b))
        t = lambda x: torch.from_numpy(np.ascontiguousarray(x))[None].float().div_(255)  # noqa: E731
        return t(a), t(b)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True, help="the fine-tuning config: its network, canvas, rates and cache")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lmax", type=float, default=16.0, help="the longest blur, px of the 1448 px sheet")
    ap.add_argument("--gap", type=float, nargs=2, default=(0.1, 0.5), help="the second blur longer by this share of lmax (a range)")
    ap.add_argument("--lr-scale", type=float, default=1.0, help="every learning rate of the config times this")
    a = ap.parse_args()
    cfg = load_config(a.config)
    d, t = cfg["data"], cfg["train"]
    seed_everything(cfg["seed"])
    paths = ([cache_path(cfg, "train", i) for i in train_table(cfg)["image_id"]]
             + [cache_path(cfg, "test", i) for i in test_table(cfg)["image_id"]])
    H, W = canvas(d["image_size"], d.get("aspect", 1.0))
    accumulate = int(t.get("accumulate", 1))
    pairs = t["batch_size"] // 2 // accumulate                   # a batch of 16 photographs is 8 pairs
    dl = DataLoader(Pairs(paths, H, W, a.lmax, t["max_shift"], tuple(a.gap)), batch_size=pairs, shuffle=True, drop_last=True,
                    num_workers=t["num_workers"], worker_init_fn=worker_init, persistent_workers=t["num_workers"] > 0,
                    generator=torch.Generator().manual_seed(cfg["seed"]))
    dev = device()
    model = build_model(cfg, prior=0.5).to(dev)
    lr = t["lr"] * a.lr_scale
    opt = torch.optim.AdamW(param_groups(model, t["weight_decay"], lr, t.get("backbone_lr", 1.0), t.get("layer_decay")),
                            lr=lr, betas=tuple(t.get("betas", (0.9, 0.999))))
    steps = len(dl) // accumulate
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_at(s, a.epochs * steps, t["warmup"]))
    scaler = grad_scaler(dev, t["amp"])
    print(f"{len(paths)} sheets, {a.epochs} epochs of {steps} steps ({pairs * accumulate} pairs each), blur up to {a.lmax} px")
    for epoch in range(1, a.epochs + 1):
        model.train()
        start, losses, right = time.time(), [], []
        opt.zero_grad(set_to_none=True)
        for i, (x1, x2) in enumerate(dl):
            if i >= steps * accumulate:
                break
            x = torch.cat([x1, x2]).to(dev, non_blocking=True)
            with autocast(dev, t["amp"]):
                z = model(x).float()
            diff = z[:len(x1)] - z[len(x1):]                       # the sharper one should score higher
            loss = F.softplus(-diff).mean()
            scaler.scale(loss / accumulate).backward()
            losses.append(loss.item())
            right.append((diff > 0).float().mean().item())
            if (i + 1) % accumulate:
                continue
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            opt.zero_grad(set_to_none=True)
        print(f"  epoch {epoch}  loss {np.mean(losses):.4f}  pairs ranked right {np.mean(right):.3f}  "
              f"seconds {time.time() - start:.0f}", flush=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": cfg, "state_dict": model.state_dict(),
                "pretext": {"task": "motion blur ranking", "epochs": a.epochs, "lmax": a.lmax, "gap": list(a.gap), "lr_scale": a.lr_scale}}, out)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
