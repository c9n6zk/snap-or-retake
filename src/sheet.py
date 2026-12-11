"""The sheet in a photograph: a corner detector, and the photograph rectified to a flat A4 with it.

The course's labels were computed on the page rectified to a flat A4 (practices/001.md, section 3), and page detection
and perspective rectification from the pixels are allowed at prediction time (practices/README.md, section 2). The
markers are painted out, so the corners are learned, from the outlines that scripts/sheet_labels.py derives for the
training photographs: `SheetHeat` (four heatmaps on a small feature pyramid over ResNet-18, each corner the expectation
of its map; held-out corner error 2.2 % of the long side at the median) or the first version, `SheetNet` (ResNet-18
regressing the eight numbers; 3.5 %). Its output is a function of the one photograph and these frozen weights.

    python -m src.sheet train [--kind heat] [--holdout 0] --out models/sheet/heat.pt   # with --holdout: the corner error on a fold
    python -m src.sheet rectify --weights models/sheet/heat.pt --work data/work/sheet2 # <work>/{train,test}_1448/<id>.jpg
    python -m src.sheet train --size 640 --out models/sheet/heat640.pt                 # the detector at another input size;
    python -m src.sheet rectify --size 640 --weights models/sheet/heat640.pt --work data/work/sheet13  # rectify at that size
"""
from __future__ import annotations

import argparse
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, Dataset

from src.config import device
from src.data import assign_folds

RAW = Path("data/raw")
WORK = Path("data/work/sheet")
SRC_CACHE = Path("data/work/reference")      # the detector reads the 1024 px copies
SIZE = 384                                   # the detector's square input (--size: another one, e.g. heat640.pt's 640)
A4 = (1024, 1448)                            # width, height of the rectified page (about 125 dpi)
MARGIN = 0.05                                # the rectified sheet keeps this much of its surroundings on each side
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def order(pts: np.ndarray) -> np.ndarray:
    """Corners as top-left, top-right, bottom-right, bottom-left in the image: clockwise from the one nearest the origin."""
    pts = np.asarray(pts, np.float32)
    c = pts.mean(0)
    p = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]
    return np.roll(p, -int(np.argmin(p.sum(1))), axis=0)


# ------------------------------------------------------------------ the detector

class SheetNet(nn.Module):
    """ImageNet ResNet-18; 8 outputs, the corners in the input's coordinates divided by its side."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.net = torchvision.models.resnet18(weights=w)
        self.net.fc = nn.Linear(512, 8)
        nn.init.zeros_(self.net.fc.weight)
        with torch.no_grad():
            self.net.fc.bias.copy_(torch.tensor([0.2, 0.15, 0.8, 0.15, 0.8, 0.85, 0.2, 0.85]))

    def forward(self, x):
        return self.net(x)


class SheetHeat(nn.Module):
    """Four heatmaps at stride 8 from a small feature pyramid on ResNet-18 (strides 8, 16, 32 summed); each corner is
    the expectation of its softmax-normalised map (soft-argmax), so the output is the same eight numbers as SheetNet's,
    found where the corner is instead of read off a pooled vector."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        r = torchvision.models.resnet18(weights=w)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1)
        self.l2, self.l3, self.l4 = r.layer2, r.layer3, r.layer4
        self.lat2, self.lat3, self.lat4 = nn.Conv2d(128, 128, 1), nn.Conv2d(256, 128, 1), nn.Conv2d(512, 128, 1)
        self.head = nn.Sequential(nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(128, 4, 1))

    def forward(self, x, spread: bool = False):
        c2 = self.l2(self.stem(x))
        c3 = self.l3(c2)
        c4 = self.l4(c3)
        p = F.interpolate(self.lat4(c4), size=c3.shape[-2:], mode="bilinear", align_corners=False) + self.lat3(c3)
        p = F.interpolate(p, size=c2.shape[-2:], mode="bilinear", align_corners=False) + self.lat2(c2)
        h = self.head(p)
        n, k, hh, ww = h.shape
        prob = torch.softmax(h.flatten(2).float(), -1).view(n, k, hh, ww)
        xs = (torch.arange(ww, device=x.device) + 0.5) / ww
        ys = (torch.arange(hh, device=x.device) + 0.5) / hh
        px, py = prob.sum(2), prob.sum(3)
        mx, my = (px * xs).sum(-1), (py * ys).sum(-1)
        out = torch.stack([mx, my], -1).flatten(1)
        if spread:                       # the spread of each map, kept small in training so that the maps stay peaked
            var = (px * (xs - mx[..., None]) ** 2).sum(-1) + (py * (ys - my[..., None]) ** 2).sum(-1)
            return out, var
        return out


def load_detector(weights) -> nn.Module:
    """SheetHeat or SheetNet, whichever the weights are for."""
    sd = torch.load(weights, map_location="cpu")
    model = SheetNet(pretrained=False) if any(k.startswith("net.") for k in sd) else SheetHeat(pretrained=False)
    model.load_state_dict(sd)
    return model


def letterbox_rgb(img: np.ndarray, size: int = SIZE) -> tuple[np.ndarray, float, int, int]:
    """Scaled to fit a square, centred on grey; with the scale and offsets that map photograph pixels into it."""
    h, w = img.shape[:2]
    s = size / max(h, w)
    im = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    out = np.full((size, size, 3), 128, np.uint8)
    top, left = (size - im.shape[0]) // 2, (size - im.shape[1]) // 2
    out[top:top + im.shape[0], left:left + im.shape[1]] = im
    return out, s, left, top


def to_tensor(img: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(((img.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1).copy())


class Sheets(Dataset):
    """Photographs (1024 px copies) with their corners as fractions of width and height."""

    def __init__(self, ids, corners=None, augment: bool = False, split: str = "train", size: int = SIZE):
        self.ids, self.corners, self.augment, self.split = list(ids), corners, augment, split
        self.size = size                 # carried by the dataset: a spawned loader worker never sees a changed SIZE
        self.rng = None                  # made in each loader worker from its own seed (a shared one repeats itself)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        img = cv2.cvtColor(cv2.imread(str(SRC_CACHE / f"{self.split}_1024" / f"{self.ids[i]}.jpg")), cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        box, s, left, top = letterbox_rgb(img, self.size)
        if self.corners is None:
            return to_tensor(box), torch.zeros(8)
        p = self.corners[i].reshape(4, 2) * [w, h] * s + [left, top]
        if self.augment:
            box, p = self._augment(box, p)
        return to_tensor(box), torch.from_numpy((order(p) / self.size).ravel().astype(np.float32))

    def _augment(self, box, p):
        if self.rng is None:
            info = torch.utils.data.get_worker_info()
            self.rng = np.random.default_rng(info.seed if info else None)
        r = self.rng
        size = self.size
        c = size / 2
        m = cv2.getRotationMatrix2D((c, c), float(r.choice([0, 90, 180, 270]) + r.uniform(-12, 12)), float(r.uniform(0.8, 1.1)))
        m[:, 2] += r.uniform(-0.08, 0.08, 2) * size
        box = cv2.warpAffine(box, m, (size, size), borderValue=(128, 128, 128))
        p = p @ m[:, :2].T + m[:, 2]
        if r.random() < 0.5:
            box, p = box[:, ::-1].copy(), np.column_stack([size - 1 - p[:, 0], p[:, 1]])
        box = np.clip(box.astype(np.float32) * r.uniform(0.7, 1.3) + r.uniform(-30, 30), 0, 255).astype(np.uint8)
        return box, p


def train(args) -> None:
    torch.manual_seed(0)
    dev = device()
    lab = pd.read_csv(WORK / args.labels).merge(pd.read_csv(RAW / "train.csv")[["image_id", "group_strict"]])
    corners = lab[[f"{a}{k}" for k in range(4) for a in "xy"]].to_numpy(np.float32)
    fold = assign_folds(lab, "group_strict", 4)
    tr = np.ones(len(lab), bool) if args.holdout < 0 else fold != args.holdout
    dl = DataLoader(Sheets(lab.image_id[tr], corners[tr], augment=True, size=args.size), batch_size=16 if args.kind == "heat" else 32, shuffle=True,
                    num_workers=8, persistent_workers=True, drop_last=True)
    model = (SheetHeat() if args.kind == "heat" else SheetNet()).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1, k / 100) * 0.5 * (1 + math.cos(math.pi * k / steps)))
    for ep in range(args.epochs):
        model.train()
        tot = 0.0
        for x, y in dl:
            x, y = x.to(dev), y.to(dev)
            if args.kind == "heat":
                out, var = model(x, spread=True)
                loss = F.l1_loss(out, y) + 0.1 * var.mean()
            else:
                loss = F.smooth_l1_loss(model(x), y, beta=0.02)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        msg = f"epoch {ep + 1:2d} loss {tot / len(dl):.5f}"
        if args.holdout >= 0 and (ep + 1) % 5 == 0:
            va = ~tr
            pred = corners_of(model, list(lab.image_id[va]), "train", size=args.size)
            err = np.linalg.norm((pred - corners[va]).reshape(-1, 4, 2) * lab[["width", "height"]].to_numpy()[va, None, :]
                                 / lab[["width", "height"]].to_numpy()[va].max(1)[:, None, None], axis=2)
            msg += f"  held-out corner error: median {np.median(err) * 100:.2f} %, 90th {np.percentile(err, 90) * 100:.2f} % of the long side"
        print(msg, flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out)
    print(f"-> {out}")


@torch.no_grad()
def corners_of(model: SheetNet, ids, split: str, batch: int = 32, size: int = SIZE) -> np.ndarray:
    """Predicted corners (top-left, top-right, bottom-right, bottom-left) as fractions of width and height."""
    dev = next(model.parameters()).device
    model.eval()
    out = []
    for k in range(0, len(ids), batch):
        chunk = ids[k:k + batch]
        imgs = [cv2.cvtColor(cv2.imread(str(SRC_CACHE / f"{split}_1024" / f"{i}.jpg")), cv2.COLOR_BGR2RGB) for i in chunk]
        boxes = [letterbox_rgb(im, size) for im in imgs]
        x = torch.stack([to_tensor(b[0]) for b in boxes]).to(dev)
        p = model(x).float().cpu().numpy().reshape(-1, 4, 2) * size
        for im, (_, s, left, top), q in zip(imgs, boxes, p):
            h, w = im.shape[:2]
            out.append((order((q - [left, top]) / s) / [w, h]).ravel())
    return np.array(out, np.float32)


# ------------------------------------------------------------------ rectification

def rectify(img: np.ndarray, corners: np.ndarray, interp: str = "area") -> np.ndarray:
    """The photograph warped so that the sheet is an upright A4 filling the frame, a thin margin kept.

    `corners` as fractions of width and height, clockwise from the top-left. The long sides become
    vertical; whether the page ends up upside down is left open, as the label does not depend on it.

    `interp` (data.rectify): "area", the sheet2 caches' choice, which warpPerspective does not support and
    silently runs as bilinear; "cubic" keeps the fine detail the label is about (measured on 40 sheets at the
    1024 px canvas: 1.37 times the Laplacian variance of bilinear, 1.53 times on the smallest fifth of the pages,
    which rectification enlarges).
    """
    h, w = img.shape[:2]
    q = corners.reshape(4, 2) * [w, h]
    horiz = np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])
    vert = np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])
    if horiz > vert:
        q = np.roll(q, -1, axis=0)
    W, H = A4
    mx, my = MARGIN * W, MARGIN * H
    dst = np.array([[mx, my], [W - mx, my], [W - mx, H - my], [mx, H - my]], np.float32)
    m = cv2.getPerspectiveTransform(q.astype(np.float32), dst)
    flag = {"area": cv2.INTER_AREA, "cubic": cv2.INTER_CUBIC}[interp]
    return cv2.warpPerspective(img, m, (W, H), flags=flag, borderMode=cv2.BORDER_CONSTANT,
                               borderValue=(128, 128, 128))


def rectify_all(weights: str | Path, work: str | Path = WORK, interp: str = "area", size: int = SIZE) -> None:
    """Every training and test photograph rectified with the detector `weights`, into <work>/{split}_1448.

    Idempotent: a photograph already rectified is skipped. The detector reads the 1024 px copies of
    src/prepare.py's reference cache, which are made here first if they are missing.
    """
    from src.data import resize_photo
    todo = {}
    for split, table in (("train", "train.csv"), ("test", "sample_submission.csv")):
        ids = list(pd.read_csv(RAW / table).image_id)
        for i in ids:
            src = SRC_CACHE / f"{split}_1024" / f"{i}.jpg"
            if not src.exists():
                resize_photo(RAW / split / f"{i}.jpg", src, 1024)
        todo[split] = [i for i in ids if not (Path(work) / f"{split}_{A4[1]}" / f"{i}.jpg").exists()]
    # the interpolation a cache was written with, so that a changed data.rectify cannot silently reuse it
    # (a cache without the note is sheet2's, written with "area")
    note = Path(work) / "rectify.txt"
    made = note.read_text().strip() if note.exists() else ("area" if any(Path(work).glob("*_1448/*.jpg")) else None)
    if made is not None and made != interp:
        raise SystemExit(f"{work} was rectified with {made!r}, the config asks for {interp!r}: use another data.work")
    Path(work).mkdir(parents=True, exist_ok=True)
    note.write_text(interp + "\n")
    if not any(todo.values()):
        return
    dev = device()
    model = load_detector(weights).to(dev)
    for split, ids in todo.items():
        if not ids:
            continue
        c = corners_of(model, ids, split, size=size)
        dst = Path(work) / f"{split}_{A4[1]}"
        dst.mkdir(parents=True, exist_ok=True)
        corners = pd.DataFrame(c, columns=[f"{a}{k}" for k in range(4) for a in "xy"]).assign(image_id=ids)
        known = Path(work) / f"pred_{split}.csv"
        if known.exists():                       # photographs rectified by an earlier run keep their corners
            old = pd.read_csv(known)
            corners = pd.concat([old[~old.image_id.isin(ids)], corners], ignore_index=True)
        corners.to_csv(known, index=False)

        def one(j):
            img = cv2.imread(str(RAW / split / f"{ids[j]}.jpg"))
            cv2.imwrite(str(dst / f"{ids[j]}.jpg"), rectify(img, c[j], interp), [cv2.IMWRITE_JPEG_QUALITY, 95])

        with ThreadPoolExecutor(12) as ex:
            list(ex.map(one, range(len(ids))))
        print(f"{split}: {len(ids)} rectified -> {dst}", flush=True)


def sheet_long_px(work: str | Path, split: str) -> pd.Series:
    """The sheet's long side in the photograph, in the photograph's own pixels, per image_id: the mean of the two
    longest sides of the quadrilateral the detector found (<work>/pred_<split>.csv, written by `rectify_all`).

    How much of the page's detail the photograph holds. A sheet 1700 px long is shrunk to fit a 1024 px canvas and
    loses detail the label was computed from; one 1100 px long is not (src/predict.py, --large, row 93)."""
    from PIL import Image
    corners = pd.read_csv(Path(work) / f"pred_{split}.csv").set_index("image_id")[[f"{a}{k}" for k in range(4) for a in "xy"]]
    out = {}
    for i, c in zip(corners.index, corners.to_numpy(float)):
        with Image.open(RAW / split / f"{i}.jpg") as im:        # the header only: the photograph's width and height
            q = c.reshape(4, 2) * im.size
        out[i] = float(np.sort(np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1))[2:].mean())
    return pd.Series(out)


def cmd_rectify(args) -> None:
    rectify_all(args.weights, args.work, args.interp, args.size)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["train", "rectify"])
    p.add_argument("--holdout", type=int, default=-1)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--out", default="models/sheet/sheet.pt")
    p.add_argument("--weights", default="models/sheet/sheet.pt")
    p.add_argument("--work", default=str(WORK))
    p.add_argument("--interp", choices=["area", "cubic"], default="area", help="rectify: data.rectify (area runs as bilinear)")
    p.add_argument("--kind", choices=["heat", "regress"], default="heat")
    p.add_argument("--size", type=int, default=SIZE, help="the detector's square input: train and rectify at the same size "
                   "(heat640.pt: 640; a detector at 640 px finds the same corners to 2.2 %%, but its sheet scores better, row 81)")
    p.add_argument("--labels", default="corners.csv", help="in data/work/sheet: corners.csv, or corners_med.csv (the median of five registrations)")
    args = p.parse_args()
    {"train": train, "rectify": cmd_rectify}[args.cmd](args)


if __name__ == "__main__":
    main()
