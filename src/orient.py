"""Which way up the sheet is: rectification makes the page's long side vertical but leaves open whether its top is up.

The label was computed on the page the right way up (the markers fixed that), and the networks score an upside-down sheet
lower than the same sheet upright (row 84: DINOv2 with layer decay, the training sheets it calls turned, 0.0992 as they
are against 0.0866 turned upright). A photograph of a page lying sideways comes out upside down half the time, and the
test has twice the training share of such photographs (about 12 % of its sheets against 5 %).

The check is self-supervised and uses no OCR: an ImageNet ResNet-18 learns to tell a training sheet from the same sheet
turned by 180 degrees. Most sheets are upright, so it learns which way up print is, and a sheet that shows its page
upside down already scores as turned. A sheet whose `p_turned` exceeds THRESHOLD is turned by 180 degrees; its output is
a function of that one sheet and these frozen weights.

    python -m src.orient train --work data/work/sheet2 --out models/sheet/orient.pt          # every training sheet
    python -m src.orient train --work data/work/sheet2 --half 0 --out models/sheet/orient_h0.pt   # pages of odd layout_id
    python -m src.orient upright --weights models/sheet/orient.pt --work data/work/sheet2 --out data/work/sheet2u --splits test
                    # <out>/<split>_1448: the turned sheets, and a link to the sheet as it is for every other one
    (row 84's validation: --weights orient_h0.pt on the sheets of even layout_id, orient_h1.pt on the odd ones)
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader, Dataset

from src.config import device
from src.sheet import A4, RAW

H, W = 448, 320                              # the sheet as the check sees it
THRESHOLD = 0.8


class Sheets(Dataset):
    """Training: each sheet once, turned at random (label 1 if turned). Scoring: each sheet as it is, then turned."""

    def __init__(self, paths, train: bool):
        self.paths, self.train = list(paths), train

    def __len__(self):
        return len(self.paths) * (1 if self.train else 2)

    def __getitem__(self, i):
        j, turn = (i, None) if self.train else (i // 2, i % 2)
        im = cv2.resize(cv2.imread(str(self.paths[j]), cv2.IMREAD_GRAYSCALE), (W, H), interpolation=cv2.INTER_AREA)
        if turn is None:
            turn = np.random.randint(2)
        if turn:
            im = im[::-1, ::-1]
        x = torch.from_numpy(np.ascontiguousarray(im)).float().div(255).sub(0.45).div(0.25)[None].repeat(3, 1, 1)
        return x, torch.tensor(float(turn))


def network(pretrained: bool = True) -> nn.Module:
    m = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
    m.fc = nn.Linear(512, 1)
    return m


def fit(paths, epochs: int = 3) -> nn.Module:
    dev = device()
    m = network().to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=0.01)
    dl = DataLoader(Sheets(paths, True), batch_size=32, shuffle=True, num_workers=4)
    for e in range(epochs):
        m.train()
        tot = n = 0
        for x, y in dl:
            x, y = x.to(dev), y.to(dev)
            loss = nn.functional.binary_cross_entropy_with_logits(m(x).squeeze(1), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
            n += len(y)
        print(f"  epoch {e}: loss {tot / n:.4f}", flush=True)
    return m


@torch.no_grad()
def score(m: nn.Module, paths) -> np.ndarray:
    """P(turned) of each sheet as it is, averaged with 1 - P(turned) of the same sheet turned."""
    dev = device()
    m = m.to(dev).eval()
    out = []
    for x, _ in DataLoader(Sheets(paths, False), batch_size=64, num_workers=4):
        out.append(torch.sigmoid(m(x.to(dev)).squeeze(1)).cpu())
    p = torch.cat(out).numpy().reshape(-1, 2)
    return (p[:, 0] + 1 - p[:, 1]) / 2


def load(weights: str | Path) -> nn.Module:
    m = network(pretrained=False)
    m.load_state_dict(torch.load(weights, map_location="cpu"))
    return m


def cmd_train(a) -> None:
    torch.manual_seed(0)
    meta = pd.read_csv(RAW / "train.csv")
    if a.half is not None:                   # train on the pages of the other parity, to score this one honestly
        meta = meta[meta["layout_id"] % 2 != a.half]
    m = fit([Path(a.work) / f"train_{A4[1]}" / f"{i}.jpg" for i in meta.image_id])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(m.state_dict(), a.out)
    print("->", a.out)


def cmd_upright(a) -> None:
    """<out>/<split>_1448 for every sheet <work> holds: a link to it, or the sheet turned by 180 degrees when the check
    calls it turned; <out>/orient_<split>.csv the scores."""
    m = load(a.weights)
    for split, table in (("train", "train.csv"), ("test", "sample_submission.csv")):
        if split not in a.splits:
            continue
        ids = pd.read_csv(RAW / table).image_id
        if a.half is not None and split == "train":
            ids = ids[pd.read_csv(RAW / "train.csv").set_index("image_id").loc[ids, "layout_id"].to_numpy() % 2 == a.half]
        src = Path(a.work) / f"{split}_{A4[1]}"
        have = [i for i in ids if (src / f"{i}.jpg").exists()]
        p = score(m, [src / f"{i}.jpg" for i in have])
        dst = Path(a.out) / f"{split}_{A4[1]}"
        dst.mkdir(parents=True, exist_ok=True)
        for i, q in zip(have, p):
            f = dst / f"{i}.jpg"
            if f.exists() or f.is_symlink():
                f.unlink()
            if q > a.threshold:
                cv2.imwrite(str(f), cv2.imread(str(src / f"{i}.jpg"))[::-1, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
            else:
                os.symlink(os.path.relpath(src / f"{i}.jpg", dst), f)
        scores = pd.DataFrame({"image_id": have, "p_turned": p})
        f = Path(a.out) / f"orient_{split}.csv"
        if f.exists() and a.half is not None:
            scores = pd.concat([pd.read_csv(f).loc[lambda d: ~d.image_id.isin(have)], scores])
        scores.to_csv(f, index=False)
        print(f"{split}: {int((p > a.threshold).sum())} of {len(have)} sheets turned -> {dst}", flush=True)
    note = Path(a.work) / "rectify.txt"
    (Path(a.out) / "rectify.txt").write_text(note.read_text() if note.exists() else "area\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("cmd", choices=["train", "upright"])
    p.add_argument("--work", default="data/work/sheet2", help="a rectification cache")
    p.add_argument("--out", required=True, help="train: the weights; upright: the upright cache")
    p.add_argument("--weights", default="models/sheet/orient.pt")
    p.add_argument("--half", type=int, choices=[0, 1], help="the layout_id parity left out of training / scored")
    p.add_argument("--splits", nargs="+", default=["train", "test"])
    p.add_argument("--threshold", type=float, default=THRESHOLD)
    a = p.parse_args()
    {"train": cmd_train, "upright": cmd_upright}[a.cmd](a)


if __name__ == "__main__":
    main()
