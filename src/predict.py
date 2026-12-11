"""Predict the test photographs and write a submission.

    python -m src.predict models/reference/smallcnn_768_foldall_seed42.pt
    python -m src.predict a.pt b.pt c.pt --out submissions/ensemble.csv

With several checkpoints the predictions are averaged; --tta also averages
over mirrored views of each photograph (src/evaluate.py). Every photograph is
predicted on its own; nothing about one test image influences another (rule
"one image in, one prediction out").
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

from src.data import TARGET, cache_path, photos, test_table
from src.evaluate import predict, predict_sizes
from src.model import load_checkpoint


def _spread(p, have: np.ndarray) -> np.ndarray:
    """Predictions for the photographs a view holds, NaN for the rest."""
    out = np.full(len(have), np.nan, dtype=np.asarray(p).dtype)
    out[have] = p
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Write a submission from one or more checkpoints")
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--out", default="submissions/reference.csv")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tta", default=None, choices=["none", "hflip", "flips"],
                    help="average over mirrored views of each photograph too; default: the checkpoint "
                         "config's predict.tta, else none")
    ap.add_argument("--views", nargs="*", default=None,
                    help="other rectification caches (data.work folders, e.g. data/work/sheet): each checkpoint's prediction "
                         "is the mean over its own cache and these, the same photograph rectified from another corner "
                         "detector's corners; default: the checkpoint config's predict.views, else none")
    ap.add_argument("--work", default=None,
                    help="this rectification cache in place of the checkpoint config's data.work, e.g. its upright "
                         "version (src/orient.py)")
    ap.add_argument("--sizes", type=int, nargs="*", default=None,
                    help="input sizes to average over (multi-scale TTA); default: the checkpoint config's "
                         "predict.sizes, else the training size only")
    ap.add_argument("--large", type=int, default=None,
                    help="a larger input size for the photographs that hold more detail than the training size shows: "
                         "a photograph whose sheet is at least --large-from px long (src/sheet.py, sheet_long_px, from the "
                         "checkpoint's own detector cache) is predicted at this size too, on the checkpoint's cache, and "
                         "that prediction gets --large-share of its weight, the mean over the views the rest (row 93)")
    ap.add_argument("--large-from", type=float, default=1300.0)
    ap.add_argument("--large-share", type=float, default=0.5)
    a = ap.parse_args()

    preds, sub = [], None
    for ck in a.checkpoints:
        model, cfg = load_checkpoint(ck)
        sub = test_table(cfg)
        detector_cache = cfg["data"]["work"]                    # where the checkpoint's detector wrote its corners
        if a.work:
            cfg = {**cfg, "data": {**cfg["data"], "work": a.work}}
        paths = [cache_path(cfg, "test", i) for i in sub["image_id"]]
        missing = [p for p in paths if not p.exists()]
        if missing:
            raise SystemExit(f"{len(missing)} test photographs are not resized yet; "
                             f"run python -m src.prepare first")
        tta = a.tta or cfg.get("predict", {}).get("tta", "none")
        sizes = a.sizes or cfg.get("predict", {}).get("sizes")
        views = a.views if a.views is not None else cfg.get("predict", {}).get("views", [])
        per_view = []
        for work in [cfg["data"]["work"]] + list(views):       # predict.views: the mean over rectifications too
            c = {**cfg, "data": {**cfg["data"], "work": work}}
            # a view may hold only some photographs (src/markers.py: those whose markers were found); each photograph
            # is averaged over the views that hold it, and the checkpoint's own cache holds them all
            have = np.array([cache_path(c, "test", i).exists() for i in sub["image_id"]])
            ids = sub["image_id"][have]
            if sizes:
                p = predict_sizes(model, c, "test", ids, sizes, cfg["train"]["amp"], tta, a.batch_size, a.workers)
            else:
                dl = DataLoader(photos(c, "test", ids), batch_size=a.batch_size, num_workers=a.workers)
                p = predict(model, dl, cfg["train"]["amp"], tta=tta)
            per_view.append(p if have.all() else _spread(p, have))
        p = np.mean(per_view, axis=0) if not np.isnan(per_view).any() else np.nanmean(per_view, axis=0)
        if a.large:                                             # the large sheets once more, at the larger input
            from src.sheet import sheet_long_px
            big = sheet_long_px(detector_cache, "test").reindex(sub["image_id"]).to_numpy() >= a.large_from
            c = {**cfg, "data": {**cfg["data"], "image_size": a.large}}
            dl = DataLoader(photos(c, "test", sub["image_id"][big]), batch_size=a.batch_size, num_workers=a.workers)
            p = np.asarray(p, dtype=float)
            p[big] = (1 - a.large_share) * p[big] + a.large_share * np.asarray(predict(model, dl, cfg["train"]["amp"], tta=tta), dtype=float)
        preds.append(p)
        print(f"{ck}: mean {preds[-1].mean():.4f}, sd {preds[-1].std():.4f}")

    sub[TARGET] = np.clip(np.mean(preds, axis=0), 0, 1).round(5)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out, index=False)
    print(f"{len(sub)} rows -> {out}")


if __name__ == "__main__":
    main()
