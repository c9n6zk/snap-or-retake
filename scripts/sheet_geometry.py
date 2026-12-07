"""How large the page is in each photograph, and test weights for the out-of-fold score from it.

    python scripts/sheet_geometry.py [--work data/work/sheet2] [--bins 10]

From the corners the detector found (<work>/pred_{train,test}.csv, normalised to the image, src/sheet.py) and the
photograph's size: `px`, the square root of the page's area in pixels of the released image, i.e. how many pixels the
text had before rectification stretched every page to 1024 x 1448; `frac`, the page's share of the frame; `minside`,
its shortest edge in pixels. Written to <work>/geometry_{train,test}.csv.

The test pages are smaller (median px 1230 against 1344), and the smallest fifth of the training pages is where every
network errs most. The out-of-fold score weights the training photographs equally, so it under-counts that case.
<work>/../test_weights_sheet.csv holds, per training photograph, the ratio of the test's to the training set's share in
its `px` bin (bins at the training quantiles): `python scripts/oof.py models/<n> --weights data/work/test_weights_sheet.csv`
is then the out-of-fold RMSE as if the training photographs had the test's page sizes. Nothing about any single test
photograph enters it, only the distribution of one per-image quantity, and it is used to compare models, never as an
input to them.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

RAW = Path("data/raw")


def geometry(work: Path, split: str) -> pd.DataFrame:
    c = pd.read_csv(work / f"pred_{split}.csv").set_index("image_id")
    size = np.array([Image.open(RAW / split / f"{i}.jpg").size for i in c.index], dtype=float)   # (W, H)
    x = c[[f"x{k}" for k in range(4)]].to_numpy() * size[:, [0]]
    y = c[[f"y{k}" for k in range(4)]].to_numpy() * size[:, [1]]
    area = 0.5 * np.abs(sum(x[:, k] * y[:, (k + 1) % 4] - x[:, (k + 1) % 4] * y[:, k] for k in range(4)))
    sides = np.stack([np.hypot(x[:, k] - x[:, (k + 1) % 4], y[:, k] - y[:, (k + 1) % 4]) for k in range(4)], 1)
    return pd.DataFrame({"px": np.sqrt(area), "frac": area / size.prod(1), "minside": sides.min(1)}, index=c.index)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work", default="data/work/sheet2")
    ap.add_argument("--bins", type=int, default=10)
    args = ap.parse_args()
    work = Path(args.work)
    g = {s: geometry(work, s) for s in ("train", "test")}
    for s, d in g.items():
        d.round(4).to_csv(work / f"geometry_{s}.csv")
    edges = np.quantile(g["train"].px, np.linspace(0, 1, args.bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    tr = np.digitize(g["train"].px, edges[1:-1])
    te = np.digitize(g["test"].px, edges[1:-1])
    share_tr = np.bincount(tr, minlength=args.bins) / len(tr)
    share_te = np.bincount(te, minlength=args.bins) / len(te)
    w = share_te[tr] / share_tr[tr]
    out = work.parent / "test_weights_sheet.csv"
    pd.DataFrame({"image_id": g["train"].index, "w": w}).to_csv(out, index=False)
    print(f"median px: train {g['train'].px.median():.0f}, test {g['test'].px.median():.0f}")
    print("test share per training px decile:", " ".join(f"{s:.2f}" for s in share_te))
    print(f"{out}: {len(w)} weights, effective sample size {w.sum() ** 2 / (w ** 2).sum():.0f} of {len(w)}")


if __name__ == "__main__":
    main()
