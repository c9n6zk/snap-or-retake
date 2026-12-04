"""Where a model is wrong: its out-of-fold errors sliced by label, page family, language, type size,
layout and photographer, the share of the error that a per-page or per-photographer bias explains,
and the worst photographs.

    python scripts/errors.py models/<name>                       # one experiment's four *_val.csv
    python scripts/errors.py models/a_tta models/b_tta --mean    # an ensemble: the mean of several
    python scripts/errors.py models/resnet18_bb03_768 --against models/convnext_small_768_rect_pl_tta

The slices need the metadata of train.csv (family, lang, size_pt, layout_id, photographer), which
the model never sees: they are for understanding the errors, not for predicting. --against prints
the same slices for a second experiment (or --mean ensemble, given after it) side by side, so that a
change can be read by where it helped.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "usability"


def oof(folders: list[str], raw: str) -> pd.DataFrame:
    """The pooled out-of-fold table of one experiment, or the mean prediction of several, joined to the metadata."""
    tables = []
    for folder in folders:
        files = sorted(Path(folder).glob("*_val.csv"))
        if len(files) != 4:
            raise SystemExit(f"{folder}: expected 4 *_val.csv files, found {len(files)}")
        parts = []
        for f in files:
            d = pd.read_csv(f)
            d["fold"] = int(str(f).split("_fold")[1][0])
            parts.append(d[["image_id", TARGET, "eval_ok", "fold", "pred"]])
        tables.append(pd.concat(parts).set_index("image_id").sort_index())
    t = tables[0].copy()
    t["pred"] = np.mean([x["pred"].reindex(t.index).to_numpy() for x in tables], axis=0)
    t = t[t["eval_ok"] == 1]
    meta = pd.read_csv(Path(raw) / "train.csv").set_index("image_id")
    t = t.join(meta[["family", "lang", "size_pt", "layout_id", "page_id", "photographer"]])
    t["err"] = t["pred"] - t[TARGET]
    # native-resolution edge steepness and the test-mix weight (scripts/sharpness.py), when computed
    sharp, weights = Path("data/work/sharpness.csv"), Path("data/work/test_weights.csv")
    if sharp.exists() and weights.exists():
        t = t.join(pd.read_csv(sharp).query("split == 'train'").set_index("image_id")["edge"])
        t = t.join(pd.read_csv(weights).set_index("image_id")["w"])
    return t


def rmse(x: pd.Series) -> float:
    return float(np.sqrt(np.mean(x ** 2)))


def slices(t: pd.DataFrame) -> dict[str, pd.DataFrame]:
    out = {}
    bins = pd.cut(t[TARGET], [-0.01, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 1.0])
    for name, key in [("label", bins), ("fold", t["fold"]), ("family", t["family"]), ("lang", t["lang"]),
                      ("size_pt", t["size_pt"])]:
        g = t.groupby(key, observed=True)["err"]
        out[name] = pd.DataFrame({"n": g.size(), "rmse": g.apply(rmse), "bias": g.mean()})
    if "edge" in t:      # how sharp the ink is at 2048 px; the test set has twice the training share below 1.5
        g = t.groupby(pd.cut(t["edge"], [0, 1.0, 1.5, 2.0, 3.0, 5.0, np.inf]), observed=True)["err"]
        out["edge (native sharpness)"] = pd.DataFrame({"n": g.size(), "rmse": g.apply(rmse), "bias": g.mean()})
    return out


def decomposition(t: pd.DataFrame) -> pd.DataFrame:
    """The RMSE left after removing each group's mean error: an upper bound of what adapting to that group could fix."""
    rows = [("none", rmse(t["err"]))]
    for col in ["layout_id", "page_id", "photographer", ["page_id", "photographer"]]:
        adj = t["err"] - t.groupby(col)["err"].transform("mean")
        rows.append((col if isinstance(col, str) else " x ".join(col), rmse(adj)))
    return pd.DataFrame(rows, columns=["mean error removed per", "rmse"]).set_index("mean error removed per")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folders", nargs="+", help="models/<name> folders; several with --mean is an ensemble")
    ap.add_argument("--mean", action="store_true", help="treat the folders as one ensemble (mean prediction)")
    ap.add_argument("--against", nargs="+", help="a second experiment (or ensemble) to compare with")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--worst", type=int, default=12)
    a = ap.parse_args()
    if not a.mean and len(a.folders) > 1:
        raise SystemExit("several folders need --mean (an ensemble); compare experiments with --against")
    pd.set_option("display.width", 160)

    sets = [("A", oof(a.folders, a.raw))]
    if a.against:
        sets.append(("B", oof(a.against, a.raw)))
    for label, t in sets:
        folders = a.folders if label == "A" else a.against
        tw = (f", test-weighted {np.sqrt(np.sum(t['w'] * t['err'] ** 2) / np.sum(t['w'])):.4f}"
              if "w" in t else "")
        print(f"\n=== {label}: {', '.join(folders)}  out-of-fold RMSE {rmse(t['err']):.4f}{tw} on {len(t)} photographs")
    sl = [slices(t) for _, t in sets]
    for name in sl[0]:
        table = sl[0][name].round(4)
        if len(sl) > 1:
            table = table.join(sl[1][name].round(4), lsuffix="_A", rsuffix="_B")
        print(f"\n--- by {name}\n{table.to_string()}")
    for label, t in sets:
        print(f"\n--- {label}: the error left after removing a group's mean error\n{decomposition(t).round(4).to_string()}")
    t = sets[0][1]
    big = t["err"].abs() > 0.3
    print(f"\n--- A: {int(big.sum())} photographs with |error| > 0.3 hold {t.loc[big, 'err'].pow(2).sum() / t['err'].pow(2).sum():.0%} of the squared error")
    cols = [TARGET, "pred", "err", "family", "lang", "size_pt", "photographer", "layout_id", "fold"]
    print(f"\n--- A: the {a.worst} worst photographs\n{t.reindex(t['err'].abs().sort_values(ascending=False).index)[cols].head(a.worst).round(3).to_string()}")


if __name__ == "__main__":
    main()
