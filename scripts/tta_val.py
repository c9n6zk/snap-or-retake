"""The validation predictions of an experiment's four fold models again, with test-time augmentation.

    python scripts/tta_val.py models/<name> --config configs/<name>_tta.yaml --out models/<name>_tta
    python scripts/tta_val.py models/<name> --tta hflip --out models/<name>_tta

Each fold checkpoint predicts the photographs of its own validation fold once more, averaged over
mirrored views (src/evaluate.py, `tta`), and writes a `*_val.csv` of the same form as train.py's
into --out. `python scripts/oof.py models/<name>_tta` then gives the out-of-fold RMSE of the
prediction step, for EXPERIMENTS.md; `python -m src.predict ... --tta <mode>` applies the same
step to the test photographs.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

from src.config import load_config
from src.data import TARGET, assign_folds, cache_path, photos, train_table
from src.evaluate import predict, predict_sizes, rmse
from src.model import load_checkpoint


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folder", help="models/<name>: the four fold checkpoints")
    ap.add_argument("--config", help="a config whose predict.tta names the mode (the step's config)")
    ap.add_argument("--tta", choices=["none", "hflip", "flips"], help="overrides the config's predict.tta")
    ap.add_argument("--sizes", type=int, nargs="*", help="input sizes to average over (multi-scale TTA); "
                                                        "default: the config's predict.sizes, else the training size")
    ap.add_argument("--views", nargs="*", default=[], help="other rectification caches to average over (src/predict.py)")
    ap.add_argument("--work", help="this rectification cache in place of the config's data.work (one view on its own, "
                                   "e.g. a hold-out detector's sheet: scripts/honest_views.py)")
    ap.add_argument("--folds", help="only these fold models, e.g. 0 (default: all four)")
    ap.add_argument("--large", type=int, help="a larger input size for the photographs whose sheet is at least --large-from "
                                              "px long: predicted at it too, on the checkpoint's cache, with --large-share "
                                              "of the weight (src/predict.py, row 93)")
    ap.add_argument("--large-from", type=float, default=1300.0)
    ap.add_argument("--large-share", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    step = load_config(a.config).get("predict", {}) if a.config else {}
    tta = a.tta or step.get("tta", "none")
    sizes = a.sizes or step.get("sizes")
    if tta == "none" and not sizes and not a.views and not a.work and not a.large:
        raise SystemExit("give --tta or --sizes, or --config with predict.tta or predict.sizes")

    checkpoints = sorted(p for p in Path(a.folder).glob("*_fold?_*.pt"))
    if len(checkpoints) != 4:
        raise SystemExit(f"expected 4 fold checkpoints in {a.folder}, found {len(checkpoints)}")
    if a.folds:
        checkpoints = [c for c in checkpoints if str(c).split("_fold")[1][0] in a.folds.split(",")]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for ck in checkpoints:
        model, cfg = load_checkpoint(ck)
        df = train_table(cfg)
        df["fold"] = assign_folds(df, cfg["split"]["column"], cfg["split"]["n_folds"])
        va = df[df["fold"] == int(str(ck).split("_fold")[1][0])]
        per_view = []
        for work in [a.work or cfg["data"]["work"]] + list(a.views):
            c = {**cfg, "data": {**cfg["data"], "work": work}}
            # a view may hold only some photographs (src/predict.py): each is averaged over the views that hold it
            have = np.array([cache_path(c, "train", i).exists() for i in va["image_id"]])
            v = va[have]
            if sizes:
                q = predict_sizes(model, c, "train", v["image_id"], sizes, cfg["train"]["amp"], tta, a.batch_size, a.workers)
            else:
                dl = DataLoader(photos(c, "train", v["image_id"], v[TARGET]), batch_size=a.batch_size,
                                num_workers=a.workers)
                q = predict(model, dl, cfg["train"]["amp"], tta=tta)
            if have.all():
                per_view.append(q)
            else:
                full = np.full(len(va), np.nan, dtype=np.asarray(q).dtype)
                full[have] = q
                per_view.append(full)
        p = np.mean(per_view, axis=0) if not np.isnan(per_view).any() else np.nanmean(per_view, axis=0)
        if a.large:                                             # the large sheets once more, at the larger input
            from src.sheet import sheet_long_px
            big = sheet_long_px(cfg["data"]["work"], "train").reindex(va["image_id"]).to_numpy() >= a.large_from
            c = {**cfg, "data": {**cfg["data"], "work": a.work or cfg["data"]["work"], "image_size": a.large}}
            v = va[big]
            dl = DataLoader(photos(c, "train", v["image_id"], v[TARGET]), batch_size=a.batch_size, num_workers=a.workers)
            p = np.asarray(p, dtype=float)
            p[big] = (1 - a.large_share) * p[big] + a.large_share * np.asarray(predict(model, dl, cfg["train"]["amp"], tta=tta), dtype=float)
        res = va[["image_id", TARGET, "eval_ok", "family"]].assign(pred=p)
        res.to_csv(out / (ck.stem + "_val.csv"), index=False)
        ok = res["eval_ok"] == 1
        print(f"{ck.name}: tta {tta}{' sizes ' + str(sizes) if sizes else ''}, validation RMSE {rmse(res.loc[ok, TARGET], res.loc[ok, 'pred']):.4f} "
              f"on {int(ok.sum())} photographs (eval_ok)")


if __name__ == "__main__":
    main()
