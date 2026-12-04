"""How sharp the ink is at native resolution, for every training and test photograph, and how much each
training photograph should count so that the training set has the test set's mix of sharp and soft.

    python scripts/sharpness.py            # writes data/work/sharpness.csv and data/work/test_weights.csv

The measure (`edge`): the 2048 px photograph in 128 px tiles; the tiles with text (enough contrast, some
but not too much ink); in each, the 99th percentile of |Laplacian| over the tile's contrast, so that a
dark photograph is not called soft for being dark; the median over the text tiles. Soft edges score low.
On the training set it ranks with the label at 0.44 (Spearman). The test photographs are softer: the
median is 2.4 against 4.0, and a third of them are below 1.5 against a sixth of the training ones.

The weights: the test-to-training ratio of the share of photographs in each band of `edge`. A training
photograph in a band that is twice as common in the test set counts twice in the loss (data.sample_weights
in a config) and in the test-weighted out-of-fold RMSE (scripts/oof.py --weights). This uses the test
photographs' pixels while training, never their labels or anything about one test photograph when
predicting another: domain adaptation, which the rules allow (practices/README.md, section 2). The
model never sees `edge`; it only decides how much each training photograph counts.
"""
from __future__ import annotations

import argparse
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

TILE = 128
BANDS = [0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0, np.inf]


def edge(path: Path) -> float:
    """The median over text tiles of p99(|Laplacian|) / contrast; NaN with fewer than 3 text tiles."""
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    lap = np.abs(cv2.Laplacian(g, cv2.CV_32F, ksize=3))
    h, w = g.shape
    vals = []
    for y in range(0, h - TILE + 1, TILE):
        for x in range(0, w - TILE + 1, TILE):
            t = g[y:y + TILE, x:x + TILE]
            p5, p50, p95 = np.percentile(t, [5, 50, 95])
            c = p95 - p5
            if c <= 40:
                continue
            ink = float((t < p50 - 0.5 * c).mean())
            if 0.02 < ink < 0.45:
                vals.append(np.percentile(lap[y:y + TILE, x:x + TILE], 99) / c)
    return float(np.median(vals)) if len(vals) >= 3 else float("nan")


def _row(job):
    split, image_id, path = job
    return split, image_id, edge(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/work")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [("train", i, raw / "train" / f"{i}.jpg") for i in pd.read_csv(raw / "train.csv")["image_id"]]
    jobs += [("test", i, raw / "test" / f"{i}.jpg") for i in pd.read_csv(raw / "sample_submission.csv")["image_id"]]
    with Pool(a.workers) as pool:
        rows = pool.map(_row, jobs, chunksize=8)
    df = pd.DataFrame(rows, columns=["split", "image_id", "edge"])
    df.to_csv(out / "sharpness.csv", index=False)

    band = pd.cut(df["edge"], BANDS)
    share = {s: band[df["split"] == s].value_counts(normalize=True) for s in ("train", "test")}
    ratio = (share["test"] / share["train"]).fillna(1.0)
    tr = df[df["split"] == "train"].copy()
    tr["w"] = band[tr.index].map(ratio).astype(float).fillna(1.0)    # no text tiles found: weight 1
    tr["w"] /= tr["w"].mean()                                         # the loss keeps its scale
    tr[["image_id", "w"]].to_csv(out / "test_weights.csv", index=False)
    print(pd.DataFrame({"train share": share["train"], "test share": share["test"], "weight": ratio})
          .sort_index().round(3).to_string())
    print(f"median edge: train {df.loc[df.split == 'train', 'edge'].median():.2f}, "
          f"test {df.loc[df.split == 'test', 'edge'].median():.2f}; "
          f"-> {out / 'sharpness.csv'}, {out / 'test_weights.csv'}")


if __name__ == "__main__":
    main()
