"""An ensemble of experiments: the out-of-fold RMSE of their averaged predictions, and the submission.

    python scripts/blend.py models/a models/b                       # equal weights
    python scripts/blend.py models/a models/b --weights 0.7 0.3
    python scripts/blend.py models/a models/b --fit                  # weights fitted on the folds, cross-checked
    python scripts/blend.py models/a models/b --submissions submissions/a.csv submissions/b.csv --out submissions/ab.csv

Each experiment folder holds the four *_val.csv files of its folds (train.py), so every training
photograph has one prediction per experiment; the blend averages them with the weights and scores
the eval_ok rows, exactly as scripts/oof.py scores one experiment. With --submissions, the same
weights average the experiments' submission files (each the mean of its four fold models,
src/predict.py) into one submission. An ensemble is one step of the log, however many models it
holds; its folds are the folds of the blend.

--fit finds non-negative weights that minimise the pooled out-of-fold error (least squares, no
intercept, weights normalised to sum 1) and reports them, with a cross-fitted RMSE: the weights
fitted on three folds applied to the fourth, pooled. Compare that with the equal-weight RMSE
before trusting fitted weights; with a handful of models and 1800 photographs, equal weights
are hard to beat.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls

TARGET = "usability"


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def oof_table(folder: str) -> pd.DataFrame:
    """image_id, usability, eval_ok, fold, pred of one experiment: its four fold files pooled."""
    files = sorted(Path(folder).glob("*_val.csv"))
    if len(files) != 4:
        raise SystemExit(f"{folder}: expected exactly 4 *_val.csv files, found {len(files)}")
    parts = []
    for f in files:
        d = pd.read_csv(f)
        d["fold"] = int(str(f).split("_fold")[1][0])
        parts.append(d[["image_id", TARGET, "eval_ok", "fold", "pred"]])
    t = pd.concat(parts, ignore_index=True)
    if t["image_id"].duplicated().any():
        raise SystemExit(f"{folder}: a photograph is in two folds")
    return t.set_index("image_id").sort_index()


def fit_weights(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    w, _ = nnls(P, y)
    return w / w.sum() if w.sum() > 0 else np.full(P.shape[1], 1 / P.shape[1])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folders", nargs="+", help="models/<name> of each experiment")
    ap.add_argument("--weights", type=float, nargs="*", help="one per experiment; default equal")
    ap.add_argument("--fit", action="store_true", help="fit non-negative weights on the folds instead")
    ap.add_argument("--submissions", nargs="*", help="the experiments' submission files, in the same order")
    ap.add_argument("--out", help="where the blended submission goes")
    a = ap.parse_args()

    tables = [oof_table(f) for f in a.folders]
    base = tables[0]
    for t in tables[1:]:
        if not base.index.equals(t.index):
            raise SystemExit("the experiments do not cover the same photographs")
    ok = base["eval_ok"].to_numpy() == 1
    y, fold = base[TARGET].to_numpy()[ok], base["fold"].to_numpy()[ok]
    P = np.stack([t["pred"].to_numpy()[ok] for t in tables], axis=1)

    for f, p in zip(a.folders, P.T, strict=True):
        print(f"{f}: out-of-fold {rmse(y, p):.4f}")
    equal = np.full(P.shape[1], 1 / P.shape[1])
    print(f"equal weights: out-of-fold {rmse(y, P @ equal):.4f}")

    if a.fit:
        w = fit_weights(P, y)
        cross = np.zeros_like(y)
        for k in np.unique(fold):
            cross[fold == k] = P[fold == k] @ fit_weights(P[fold != k], y[fold != k])
        print(f"fitted weights {np.round(w, 3).tolist()}: out-of-fold {rmse(y, P @ w):.4f} (in-sample), "
              f"{rmse(y, cross):.4f} cross-fitted")
        weights = w
    elif a.weights:
        if len(a.weights) != len(a.folders):
            raise SystemExit("one weight per experiment")
        weights = np.asarray(a.weights, float) / np.sum(a.weights)
        print(f"given weights {np.round(weights, 3).tolist()}: out-of-fold {rmse(y, P @ weights):.4f}")
    else:
        weights = equal
    blend = P @ weights
    for k in np.unique(fold):
        print(f"  fold {k}: {rmse(y[fold == k], blend[fold == k]):.4f} on {int((fold == k).sum())}")
    print(f"blend: out-of-fold RMSE {rmse(y, blend):.4f} on {len(y)} photographs")

    if a.submissions:
        if len(a.submissions) != len(a.folders) or not a.out:
            raise SystemExit("--submissions needs one file per experiment and --out")
        subs = [pd.read_csv(s).set_index("image_id").sort_index() for s in a.submissions]
        for s in subs[1:]:
            if not subs[0].index.equals(s.index):
                raise SystemExit("the submissions do not list the same photographs")
        out = subs[0][[]].copy()
        out[TARGET] = np.clip(sum(w * s[TARGET].to_numpy() for w, s in zip(weights, subs, strict=True)), 0, 1).round(5)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        out.reset_index().to_csv(a.out, index=False)
        print(f"{len(out)} rows -> {a.out}")


if __name__ == "__main__":
    main()
