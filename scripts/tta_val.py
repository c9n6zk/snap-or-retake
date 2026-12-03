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

from torch.utils.data import DataLoader

from src.config import load_config
from src.data import TARGET, assign_folds, photos, train_table
from src.evaluate import predict, rmse
from src.model import load_checkpoint


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folder", help="models/<name>: the four fold checkpoints")
    ap.add_argument("--config", help="a config whose predict.tta names the mode (the step's config)")
    ap.add_argument("--tta", choices=["hflip", "flips"], help="overrides the config's predict.tta")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    tta = a.tta or (load_config(a.config).get("predict", {}).get("tta") if a.config else None)
    if tta not in ("hflip", "flips"):
        raise SystemExit("give --tta, or --config with predict.tta set to hflip or flips")

    checkpoints = sorted(p for p in Path(a.folder).glob("*_fold?_*.pt"))
    if len(checkpoints) != 4:
        raise SystemExit(f"expected 4 fold checkpoints in {a.folder}, found {len(checkpoints)}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for ck in checkpoints:
        model, cfg = load_checkpoint(ck)
        df = train_table(cfg)
        df["fold"] = assign_folds(df, cfg["split"]["column"], cfg["split"]["n_folds"])
        va = df[df["fold"] == int(str(ck).split("_fold")[1][0])]
        dl = DataLoader(photos(cfg, "train", va["image_id"], va[TARGET]), batch_size=a.batch_size,
                        num_workers=a.workers)
        p = predict(model, dl, cfg["train"]["amp"], tta=tta)
        res = va[["image_id", TARGET, "eval_ok", "family"]].assign(pred=p)
        res.to_csv(out / (ck.stem + "_val.csv"), index=False)
        ok = res["eval_ok"] == 1
        print(f"{ck.name}: tta {tta}, validation RMSE {rmse(res.loc[ok, TARGET], res.loc[ok, 'pred']):.4f} "
              f"on {int(ok.sum())} photographs (eval_ok)")


if __name__ == "__main__":
    main()
