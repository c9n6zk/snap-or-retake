"""A submission from its recipe: the fold blend by group weight, the all-data models, and the two mixed.

    python scripts/final_blend.py configs/blend16.yaml            # scores the fold blend, writes the submission
    python scripts/final_blend.py configs/blend16.yaml --score    # only the out-of-fold scores
    python scripts/final_blend.py configs/blend16.yaml --predict  # first every member's test prediction from its checkpoints

With --predict, each member's submissions/<name>.csv is written anew by src.predict from its checkpoints (TTA hflip;
a member whose name ends in "L" also predicts its large sheets, those at least 1300 px long in the photograph, at a larger
input, 896 px for a network trained at 768 px and 1152 px for one trained at 1024 px, with half the weight, row 93;
a member ending in "v" also averaged over the corner regressor's sheet, one ending in "v3" over that and the 640 px
detector's sheet13 as well, one ending in "v4" over those and the sheet rectified from the painted-out markers,
data/work/sheet20, on the photographs whose markers were found, one ending in "v5" over the same four sheets each turned
the right way up where src/orient.py calls it upside down, rows 77, 81, 83 and 84):
a fold member `<x>_tta` from the four models/<x>/*_fold?_*.pt, an all-data member `<x>_all` from
models/<x>_all/*_foldall_*.pt (README, "The checkpoints"). On another GPU, or in another precision, the predictions
differ from the uploaded ones by the usual floating-point noise (about 1e-3 per photograph).

A recipe (configs/blend*.yaml) has two parts, each a list of groups with a weight and members that share it equally:

- `folds`: experiments trained on the four folds. Each member `<name>` has the four validation files of its fold
  models, with TTA, in models/<name>/ (scripts/tta_val.py, kaggle/fetch.sh) and its test predictions, the mean of its
  four fold models with TTA, in submissions/<name>.csv (src/predict.py). The blend is scored out of fold exactly as
  scripts/blend.py scores one: the eval_ok photographs, pooled over the folds; with data/work/test_weights_sheet.csv
  (scripts/sheet_geometry.py) also weighted to the test set's page sizes.
- `all`: the same recipes trained on every photograph (`--fold all`), submissions/<name>.csv each. They cannot be
  scored out of fold; their weight comes from row 37's measurement (models on more photographs beside the fold
  models beat either) and is checked only on the public leaderboard.

The submission is `all_share` of the all-data part and the rest of the fold blend: submissions/<recipe>_folds_tta.csv,
submissions/<recipe>_all.csv and submissions/<recipe>_all<share %>_tta.csv, written with scripts/mix.py as the
uploaded files were (each member's weight rounded to six decimals, every file to five), so a rebuild from the same
member files is identical to the uploaded one. Nothing here looks at the test photographs: the weights are fixed in
the recipe, and each member's test prediction depends on one photograph and that member's frozen weights.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blend import TARGET, oof_table, rmse  # noqa: E402
import mix  # noqa: E402

TEST_WEIGHTS = Path("data/work/test_weights_sheet.csv")


def members(groups: list[dict]) -> list[tuple[str, float]]:
    """(name, weight) of every member: the group's weight split equally, rounded to six decimals."""
    out = []
    for g in groups:
        for m in g["members"]:
            out.append((m, round(float(g["weight"]) / len(g["members"]), 6)))
    return out


def score(folds: list[tuple[str, float]]) -> None:
    tables = [oof_table(f"models/{n}") for n, _ in folds]
    base = tables[0]
    for (n, _), t in zip(folds, tables):
        if not base.index.equals(t.index):
            sys.exit(f"models/{n} does not cover the same photographs as models/{folds[0][0]}")
    ok = base["eval_ok"].to_numpy() == 1
    y, fold = base[TARGET].to_numpy()[ok], base["fold"].to_numpy()[ok]
    w = np.array([wt for _, wt in folds])
    p = np.stack([t["pred"].to_numpy()[ok] for t in tables], axis=1) @ w / w.sum()
    for k in np.unique(fold):
        print(f"  fold {k}: {rmse(y[fold == k], p[fold == k]):.4f} on {int((fold == k).sum())}")
    line = f"fold blend: out-of-fold RMSE {rmse(y, p):.4f} on {len(y)} photographs"
    if TEST_WEIGHTS.exists():
        tw = base.index[ok].map(pd.read_csv(TEST_WEIGHTS).set_index("image_id")["w"]).fillna(1.0).to_numpy()
        line += f", test-weighted by page size {np.sqrt(np.sum(tw * (p - y) ** 2) / np.sum(tw)):.4f}"
    print(line)


VIEWS = ["data/work/sheet"]          # a member ending in "v": also the sheet from the corner regressor (row 77)
VIEWS3 = ["data/work/sheet", "data/work/sheet13"]  # ending in "v3": and the 640 px heatmap detector's (row 81)
VIEWS4 = VIEWS3 + ["data/work/sheet20"]             # ending in "v4": and the markers' (src/markers.py, row 83)
WORK5 = "data/work/sheet2u"                          # ending in "v5": VIEWS4's sheets the right way up (src/orient.py, row 84)
VIEWS5 = ["data/work/sheetu", "data/work/sheet13u", "data/work/sheet20u"]
# a member ending in "L": its large sheets (src/sheet.py, sheet_long_px at least LARGE_FROM) also at the larger input
# for its training size, that prediction LARGE_SHARE of the weight (src/predict.py --large, row 93)
LARGE, LARGE_FROM, LARGE_SHARE = {768: 896, 1024: 1152}, 1300, 0.5


def checkpoints(name: str) -> list[Path]:
    """The checkpoints behind a member's test prediction: four fold models, or one all-data model. A name ending in
    "v" (<experiment>_ttav, <experiment>_all_allv) is the same member averaged over the rectification VIEWS as well,
    one ending in "v3" over VIEWS3, one ending in "v4" over VIEWS4, one ending in "v5" over WORK5 and VIEWS5; a final "L"
    (the large sheets also at a larger input) changes nothing about the checkpoints."""
    if name.endswith("L"):
        name = name[:-1]
    if name.endswith(("_ttav3", "_all_allv3", "_ttav4", "_all_allv4", "_ttav5", "_all_allv5")):
        name = name[:-2]
    elif name.endswith(("_ttav", "_all_allv")):
        name = name[:-1]
    if name.endswith("_all_all"):
        found, want = sorted(Path(f"models/{name[:-4]}").glob("*_foldall_*.pt")), 1
    elif name.endswith("_tta"):
        found, want = sorted(Path(f"models/{name[:-4]}").glob("*_fold[0-3]_*.pt")), 4
    else:
        sys.exit(f"{name}: a member is <experiment>_tta[v] (fold models) or <experiment>_all_all[v] (all-data model)")
    if len(found) != want:
        sys.exit(f"{name}: expected {want} checkpoint(s) in models/{name[:-4]}, found {len(found)}")
    return found


def large_size(name: str) -> int:
    """The larger input of a member ending in "L", from the training size in its experiment's name."""
    trained = [k for k in LARGE if f"_{k}_" in name]
    if len(trained) != 1:
        sys.exit(f"{name}: no training size among {sorted(LARGE)} in the name, so no larger input for it")
    return LARGE[trained[0]]


def predict(names: list[str]) -> None:
    for i, n in enumerate(names, 1):
        print(f"[{i}/{len(names)}] {n}", flush=True)
        v = n[:-1] if n.endswith("L") else n                    # the name without the "L": its last letters name the views
        cmd = [sys.executable, "-m", "src.predict", *map(str, checkpoints(n)), "--tta", "hflip",
               "--out", f"submissions/{n}.csv"] + (["--work", WORK5, "--views", *VIEWS5] if v.endswith("v5") else
                                                    ["--views", *VIEWS4] if v.endswith("v4") else
                                                    ["--views", *VIEWS3] if v.endswith("v3") else
                                                    ["--views", *VIEWS] if v.endswith("v") else [])
        if n.endswith("L"):
            cmd += ["--large", str(large_size(n)), "--large-from", str(LARGE_FROM), "--large-share", str(LARGE_SHARE)]
        subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("recipe", help="configs/blend*.yaml")
    ap.add_argument("--score", action="store_true", help="only score the fold blend out of fold")
    ap.add_argument("--predict", action="store_true", help="first write every member's test prediction anew")
    a = ap.parse_args()
    recipe = yaml.safe_load(Path(a.recipe).read_text())
    name, share = Path(a.recipe).stem, float(recipe["all_share"])
    folds, alls = members(recipe["folds"]), members(recipe["all"])
    print(f"{name}: {len(folds)} fold experiments ({4 * len(folds)} fold models), {len(alls)} all-data models, "
          f"the all-data part at {share:.0%}")
    absent = [n for n, _ in folds if len(list(Path(f"models/{n}").glob("*_val.csv"))) != 4]
    if absent and not a.score:
        print(f"not scored: no validation files in models/{absent[0]}" + (f" and {len(absent) - 1} more" if len(absent) > 1 else ""))
    else:
        score(folds)
    if a.score:
        return
    if a.predict:
        for n, _ in folds + alls:
            checkpoints(n)                       # every checkpoint in place before the first hour of predicting
        predict([n for n, _ in folds + alls])

    missing = [f"submissions/{n}.csv" for n, _ in folds + alls if not Path(f"submissions/{n}.csv").exists()]
    if missing:
        sys.exit("missing test predictions (python -m src.predict <checkpoints> --tta hflip --out <file>):\n  "
                 + "\n  ".join(missing))
    pairs = lambda ms: [x for n, w in ms for x in (f"submissions/{n}.csv", str(w))]  # noqa: E731
    f_out, a_out = f"submissions/{name}_folds_tta.csv", f"submissions/{name}_all.csv"
    out = f"submissions/{name}_all{int(round(share * 100))}_tta.csv"
    mix.main(pairs(folds) + ["--out", f_out])
    mix.main(pairs(alls) + ["--out", a_out])
    mix.main([f_out, str(round(1 - share, 3)), a_out, str(share), "--out", out])


if __name__ == "__main__":
    main()
