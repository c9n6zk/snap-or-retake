"""Fitted blend weights and a monotone calibration for a recipe's fold blend, both scored cross-fitted.

    python scripts/fit_blend.py configs/blend19.yaml

The recipe's fold part (configs/blend*.yaml, scripts/final_blend.py) gives every training photograph one out-of-fold
prediction per member. Its weights were set by hand while looking at the out-of-fold score, so that score flatters
them a little. This asks whether weights fitted by least squares do better, and whether an isotonic map from the
blend to the label (the blend was too optimistic on the worst photographs) does:

- weights: non-negative, summing to one, minimising the squared error weighted to the test set's page sizes
  (data/work/test_weights_sheet.csv), per group (the group's members averaged, as the recipe shares them) or per
  member; and the hand weights shrunk towards the fitted ones by a share alpha;
- calibration: isotonic regression of the label on the blend (sklearn, clipped to [0, 1]), and a straight line for
  comparison, each with the same photograph weights;
- every fit is cross-fitted: fitted on three folds, applied to the fourth, the four pooled. That pooled score is what
  the fitted weights would earn on photographs they were not fitted on; compare it with the hand weights' score.

Nothing here touches the test photographs. Fitted weights would go into a recipe as fixed numbers.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import nnls
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blend import TARGET, oof_table  # noqa: E402

TEST_WEIGHTS = Path("data/work/test_weights_sheet.csv")


def wrmse(y, p, w) -> float:
    return float(np.sqrt(np.sum(w * (p - y) ** 2) / np.sum(w)))


def simplex_ls(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weights b >= 0 with sum 1 that minimise sum w (X b - y)^2 (NNLS with a heavy sum-to-one row)."""
    s = np.sqrt(w / w.sum())
    A = np.vstack([X * s[:, None], 1e3 * np.ones((1, X.shape[1]))])
    b, _ = nnls(A, np.append(y * s, 1e3))
    return b / b.sum()


def cross_fit(fold: np.ndarray, fit, apply) -> np.ndarray:
    """fit(train_mask) -> model; apply(model, test_mask) -> predictions of the held-out fold; pooled."""
    out = np.zeros(len(fold))
    for k in np.unique(fold):
        out[fold == k] = apply(fit(fold != k), fold == k)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("recipe", help="configs/blend*.yaml")
    a = ap.parse_args()
    recipe = yaml.safe_load(Path(a.recipe).read_text())
    groups = recipe["folds"]
    names = [m for g in groups for m in g["members"]]
    gid = np.array([i for i, g in enumerate(groups) for _ in g["members"]])
    hand_m = np.array([float(g["weight"]) / len(g["members"]) for g in groups for _ in g["members"]])
    hand_m /= hand_m.sum()

    tables = [oof_table(f"models/{n}") for n in names]
    base = tables[0]
    for n, t in zip(names, tables):
        if not base.index.equals(t.index):
            sys.exit(f"models/{n} does not cover the same photographs as models/{names[0]}")
    ok = base["eval_ok"].to_numpy() == 1
    y, fold = base[TARGET].to_numpy()[ok], base["fold"].to_numpy()[ok]
    tw = base.index[ok].map(pd.read_csv(TEST_WEIGHTS).set_index("image_id")["w"]).fillna(1.0).to_numpy()
    ones = np.ones_like(y)
    Pm = np.stack([t["pred"].to_numpy()[ok] for t in tables], axis=1)                    # photographs x members
    Pg = np.stack([Pm[:, gid == i].mean(axis=1) for i in range(len(groups))], axis=1)   # photographs x groups
    hand_g = np.array([hand_m[gid == i].sum() for i in range(len(groups))])

    rows = []

    def report(label: str, p: np.ndarray) -> None:
        per = [wrmse(y[fold == k], p[fold == k], ones[fold == k]) for k in np.unique(fold)]
        low = y < 0.2
        rows.append((label, wrmse(y, p, ones), wrmse(y, p, tw), *per, float(np.mean(p[low] - y[low]))))

    hand = Pg @ hand_g
    report("hand weights (recipe)", hand)
    report("equal weights per group", Pg.mean(axis=1))

    fitted = {}
    for level, X in (("group", Pg), ("member", Pm)):
        for wname, w in (("test-weighted", tw), ("unweighted", ones)):
            p = cross_fit(fold, lambda tr, X=X, w=w: simplex_ls(X[tr], y[tr], w[tr]), lambda b, te, X=X: X[te] @ b)
            report(f"fitted per {level}, {wname}", p)
        fitted[level] = simplex_ls(X, y, tw)
    for alpha in (0.25, 0.5, 0.75):
        p = cross_fit(fold, lambda tr, al=alpha: (1 - al) * hand_g + al * simplex_ls(Pg[tr], y[tr], tw[tr]),
                      lambda b, te: Pg[te] @ b)
        report(f"hand -> fitted per group, alpha {alpha}", p)

    def iso(p: np.ndarray, share: float = 1.0) -> np.ndarray:
        def fit(tr):
            return IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(p[tr], y[tr], sample_weight=tw[tr])
        return (1 - share) * p + share * cross_fit(fold, fit, lambda m, te: m.predict(p[te]))

    def line(p: np.ndarray) -> np.ndarray:
        def fit(tr):
            return np.polyfit(p[tr], y[tr], 1, w=np.sqrt(tw[tr]))
        return np.clip(cross_fit(fold, fit, lambda c, te: np.polyval(c, p[te])), 0, 1)

    report("hand + isotonic", iso(hand))
    report("hand + isotonic, half", iso(hand, 0.5))
    report("hand + straight line", line(hand))

    print(f"{Path(a.recipe).stem}: {len(names)} members in {len(groups)} groups, {len(y)} photographs (eval_ok), "
          "every fit cross-fitted over the 4 folds")
    print(f"{'':42s} {'OOF':>7s} {'test-w':>7s} {'fold 0':>7s} {'fold 1':>7s} {'fold 2':>7s} {'fold 3':>7s} {'bias<.2':>8s}")
    for r in rows:
        print(f"{r[0]:42s} " + " ".join(f"{v:7.4f}" for v in r[1:7]) + f" {r[7]:+8.4f}")

    print("\nweights fitted on all four folds (test-weighted), per group, against the recipe's:")
    for g, h, f in zip(groups, hand_g, fitted["group"]):
        print(f"  {h:5.3f} -> {f:5.3f}  {g['group']}")
    print("per member, the non-zero ones:")
    for n, h, f in zip(names, hand_m, fitted["member"]):
        if f > 0.0005:
            print(f"  {h:5.3f} -> {f:5.3f}  {n}")


if __name__ == "__main__":
    main()
