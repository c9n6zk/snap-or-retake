"""The out-of-fold RMSE of one experiment: the four validation files pooled.

    python scripts/oof.py models/reference

Each fold run (`python -m src.train --fold k ... --out models/<name>`) wrote a
`*_val.csv` with its predictions for the photographs it did not train on. The
four files together hold every training photograph once. The number to compare
experiments by is the RMSE over all their rows at once, not the mean of the four
fold RMSEs: the folds differ in size (326 to 562 photographs). Only the
photographs with eval_ok == 1 count, as in `train.py`'s final line.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "usability"


def rmse(df: pd.DataFrame) -> float:
    return float(np.sqrt(np.mean((df["pred"] - df[TARGET]) ** 2)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folder", help="models/<name>, the --out folder of the four fold runs")
    ap.add_argument("--weights", help="data/work/test_weights.csv (scripts/sharpness.py): also the RMSE with "
                                      "each photograph weighted to the test set's mix of sharp and soft")
    a = ap.parse_args()
    files = sorted(Path(a.folder).glob("*_val.csv"))
    if len(files) != 4:
        sys.exit(f"expected exactly 4 *_val.csv files, found {len(files)}: {[f.name for f in files]}")

    tables = []
    for f in files:
        df = pd.read_csv(f)
        df = df[df["eval_ok"] == 1]
        print(f"{f.name}: RMSE {rmse(df):.4f} on {len(df)}")
        tables.append(df)

    pooled = pd.concat(tables, ignore_index=True)
    if pooled["image_id"].duplicated().any():
        sys.exit("a photograph is in two folds: the files do not come from one experiment's four folds")
    print(f"out-of-fold RMSE {rmse(pooled):.4f} on {len(pooled)} photographs")
    if a.weights:
        w = pooled["image_id"].map(pd.read_csv(a.weights).set_index("image_id")["w"]).fillna(1.0)
        wr = float(np.sqrt(np.sum(w * (pooled["pred"] - pooled[TARGET]) ** 2) / np.sum(w)))
        print(f"test-weighted out-of-fold RMSE {wr:.4f}")


if __name__ == "__main__":
    main()
