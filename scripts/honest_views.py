"""A recipe's fold blend on one fold as the test set sees it: rectified by corner detectors that never saw that fold.

The detectors in models/sheet/ (heat.pt, sheet.pt, heat640.pt) were trained on every training photograph, the
validation photographs among them, so a sheet member's out-of-fold score is measured on sheets rectified better than
any test sheet is. Detectors trained without fold 0 (`--holdout 0`, the same group_strict unit as the networks' fold 0)
give fold 0 the view the test set gets. This script blends the recipe's fold members on such views of fold 0, each
member averaged over a set of views, at the recipe's weights (row 81):

    python -m src.sheet train --holdout 0 --out models/sheet/heat_h0.pt                    # the heatmap detector
    python -m src.sheet train --kind regress --holdout 0 --out models/sheet/sheet_h0.pt    # the corner regressor
    python -m src.sheet train --size 640 --holdout 0 --out models/sheet/heat640_h0.pt      # the heatmap detector at 640 px
    python -m src.sheet rectify --weights models/sheet/heat_h0.pt --work data/work/sheet11
    python -m src.sheet rectify --weights models/sheet/sheet_h0.pt --work data/work/sheet10
    python -m src.sheet rectify --size 640 --weights models/sheet/heat640_h0.pt --work data/work/sheet12
    python scripts/tta_val.py models/<x> --tta hflip --work data/work/sheet11 --folds 0 --out models/views/<x>__sheet11
        (every member <x>, every sheet)
    python scripts/honest_views.py configs/blend20.yaml --members dinov --views sheet11 "sheet11 sheet10" "sheet11 sheet10 sheet12"

Each view set after the first is compared with the one before it: the change in RMSE and its 90 % interval from a
bootstrap over the fold's photographs (paired: the same resample for both).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import final_blend as fb  # noqa: E402

TARGET = "usability"


def experiment(member: str) -> str:
    for suffix in ("_ttav3", "_ttav", "_tta"):
        if member.endswith(suffix):
            return member[:-len(suffix)]
    sys.exit(f"{member}: not a fold member")


def fold_file(folder: Path, fold: int) -> pd.DataFrame:
    f = sorted(folder.glob(f"*_fold{fold}_*_val.csv"))
    if len(f) != 1:
        sys.exit(f"{folder}: expected one fold {fold} validation file, found {len(f)}")
    return pd.read_csv(f[0]).set_index("image_id").sort_index()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("recipe", help="configs/blend*.yaml: its fold members and weights")
    ap.add_argument("--members", nargs="*", default=[], help="only members starting with one of these, e.g. dinov")
    ap.add_argument("--views", nargs="+", required=True, help='view sets, each a quoted list of sheets: "sheet11 sheet10"')
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--dir", default="models/views", help="where tta_val.py wrote <x>__<sheet>/")
    ap.add_argument("--boot", type=int, default=4000)
    a = ap.parse_args()

    folds = [(experiment(n), w) for n, w in fb.members(yaml.safe_load(Path(a.recipe).read_text())["folds"])
             if not a.members or n.startswith(tuple(a.members))]
    sets = [v.split() for v in a.views]
    sheets = sorted({s for v in sets for s in v})
    first = fold_file(Path(a.dir) / f"{folds[0][0]}__{sets[0][0]}", a.fold)
    ok = (first["eval_ok"] == 1).to_numpy()
    y = first[TARGET].to_numpy()[ok]
    tw_file = Path("data/work/test_weights_sheet.csv")
    tw = (first.index[ok].map(pd.read_csv(tw_file).set_index("image_id")["w"]).fillna(1.0).to_numpy()
          if tw_file.exists() else np.ones(len(y)))
    w = np.array([wt for _, wt in folds])
    pred = {s: np.stack([fold_file(Path(a.dir) / f"{x}__{s}", a.fold).loc[first.index, "pred"].to_numpy()[ok]
                         for x, _ in folds], 1) for s in sheets}
    blends = [np.mean([pred[s] for s in v], 0) @ w / w.sum() for v in sets]

    def rmse(p, i=slice(None)):
        return np.sqrt(np.mean((p[i] - y[i]) ** 2))

    print(f"{Path(a.recipe).stem}: {len(folds)} fold members, fold {a.fold} ({len(y)} photographs, eval_ok), "
          f"each averaged over the views")
    rng = np.random.default_rng(0)
    idx = [rng.integers(0, len(y), len(y)) for _ in range(a.boot)]
    for k, (v, p) in enumerate(zip(sets, blends)):
        line = f"  {' + '.join(v):32s} {rmse(p):.4f} (test-weighted {np.sqrt(np.sum(tw * (p - y) ** 2) / np.sum(tw)):.4f})"
        if k:
            q = blends[k - 1]
            d = [rmse(p, i) - rmse(q, i) for i in idx]
            line += f"   against the set before: {rmse(p) - rmse(q):+.4f}, 90 % [{np.percentile(d, 5):+.4f}, {np.percentile(d, 95):+.4f}]"
        print(line)


if __name__ == "__main__":
    main()
