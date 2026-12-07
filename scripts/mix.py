"""A weighted mean of submission files: how the all-data models join the fold blend (rows 55 and 60).

    python scripts/mix.py submissions/a.csv 3 submissions/b.csv 1 --out submissions/ab.csv

The arguments are pairs of a submission file and its weight; the weights are normalised to sum to one. The files
must hold the same photographs (in any order); the output keeps the first file's order. Row 60's submission:

    python scripts/mix.py <the eleven *_all_all.csv, weights 3 4 4 4 2 2 2 1 1 1 8> --out submissions/x_all.csv
    python scripts/mix.py submissions/blend13_sheet_siglip_tta.csv 0.6 submissions/x_all.csv 0.4 --out ...

The all-data models have no out-of-fold score (they saw every photograph), so their weight comes from row 37's
measurement and the public score, not from a fit.
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pairs", nargs="+", help="file weight file weight ...")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if len(args.pairs) % 2:
        sys.exit("give pairs: a submission file and its weight")
    files, weights = args.pairs[0::2], [float(w) for w in args.pairs[1::2]]
    frames = [pd.read_csv(f) for f in files]
    key, col = frames[0].columns[:2]
    ids = frames[0][key]
    for f, name in zip(frames, files):
        if len(f) != len(ids) or set(f[key]) != set(ids):
            sys.exit(f"{name}: not the same photographs as {files[0]}")
    total = sum(weights)
    mix = sum(w / total * f.set_index(key)[col].loc[ids].to_numpy() for f, w in zip(frames, weights))
    pd.DataFrame({key: ids, col: mix.round(5)}).to_csv(args.out, index=False)
    print(f"{args.out}: {len(ids)} photographs, weights {[round(w / total, 3) for w in weights]}")


if __name__ == "__main__":
    main()
