"""Train lab 4's network to predict usability.

    python -m src.train --fold 0      # train on folds 1-3, report RMSE on fold 0
    python -m src.train --fold all    # train on every photograph: the model you submit

A fold run writes its checkpoint and its validation predictions; the `all` run
writes only the checkpoint, since nothing is left to validate on. Both use the
same number of epochs, the one in the config, so what you measured on a fold is
what you get from the final run. Each run prints the line to put in your notes.

What one run does, in order:
  1. reads the config and fixes the random seed,
  2. reads train.csv and deals the photographs into folds by `group_strict`,
  3. builds the data loaders from the resized copies that prepare.py wrote,
  4. builds the network and measures the pixel statistics it standardises with,
  5. trains for a fixed number of epochs with AdamW and a warm-up-cosine schedule,
  6. saves the checkpoint, the per-epoch log and (fold runs only) the
     validation predictions.
Every run is also logged to Weights & Biases (src/tracking.py); WANDB_MODE=disabled
in .env turns that off.

This file only puts the pieces together, each in a file of its own:
  src/config.py    the config, the seed, the device, mixed precision
  src/data.py      the tables, the folds, the images, the augmentation
  src/model.py     the network
  src/loss.py      the loss, and how the network's output becomes a prediction
  src/optim.py     the parameter groups and the learning-rate schedule
  src/evaluate.py  predictions for a loader, and the RMSE
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src import tracking
from src.config import autocast, device, grad_scaler, load_config, seed_everything
from src.data import TARGET, Photos, assign_folds, photos, pseudo_table, to_device, train_table, worker_init
from src.evaluate import predict, rmse
from src.loss import loss_fn, rank_loss
from src.model import AUX_CLASSES
from src.model import build_model
from src.optim import lr_at, param_groups


def pixel_stats(ds: Photos, n: int = 200) -> tuple[float, float]:
    """Mean and standard deviation of the pixels of up to `n` training photographs.

    The photographs are spread evenly over the table, not the first `n`, which
    would all come from the same few photographers. The letterbox's grey border
    is included, as it is in every image the network sees.
    """
    idx = np.linspace(0, len(ds) - 1, min(n, len(ds))).astype(int)
    x = torch.stack([ds[i][0] for i in idx])
    return float(x.mean()), float(x.std())


def aux_loss(side: dict, target: torch.Tensor, weights: dict) -> torch.Tensor:
    """The weighted side losses (model.aux) over the photographs that have metadata: squared error on the
    standardised type size, cross-entropy on the language and on the family."""
    known = torch.isfinite(target[:, 0])
    total = target.new_zeros(())
    if not known.any():
        return total
    t = target[known]
    for k, wk in weights.items():
        out = side[k][known].float()
        if k == "size_pt":
            total = total + wk * ((out.squeeze(1) - t[:, 0]) ** 2).mean()
        else:
            total = total + wk * torch.nn.functional.cross_entropy(out, t[:, 1 if k == "lang" else 2].long())
    return total


def main() -> None:
    ap = argparse.ArgumentParser(description="Train the reference model")
    ap.add_argument("--fold", required=True, help="a fold number to validate on, or 'all'")
    ap.add_argument("--config", default=None)
    ap.add_argument("--seed", type=int, default=None, help="overrides the config's seed")
    ap.add_argument("--out", default="models/reference")
    ap.add_argument("--exclude", type=int, default=None,
                    help="a measurement: leave this fold out of training too (it is not validated on)")
    a = ap.parse_args()

    # --- 1. Config and seed. Every number that changes the result comes from
    # the config; --seed exists only to measure how much the score moves
    # between seeds (a rerun with another seed is not an experiment step).
    cfg = load_config(a.config) if a.config else load_config()
    if a.seed is not None:
        cfg["seed"] = a.seed
    d, t = cfg["data"], cfg["train"]
    # The run's name ends up in every file it writes; keep it unique if you
    # change something that is not in it (or pass another --out).
    # timm/<name> networks: the slash would make a folder of the file name
    name = f"{cfg['model'].get('name', 'smallcnn').replace('/', '_')}_{d['image_size']}_fold{a.fold}_seed{cfg['seed']}"
    if a.exclude is not None:
        name += f"_ex{a.exclude}"
    # Weights & Biases, before the seed is set: whatever the logging does, it
    # cannot change a random number the training draws. The --out folder is
    # the group, so the four fold runs of one experiment sit together.
    tracking.start({**cfg, "fold": a.fold, "out": a.out}, name, group=Path(a.out).name,
                   job_type="all" if a.fold == "all" else "fold")
    seed_everything(cfg["seed"])

    # --- 2. Folds. Every unit of `group_strict` lands whole in one fold, so no
    # page and no layout is on both sides of the split. The assignment is
    # deterministic: the same train.csv gives the same folds on every machine,
    # which is what makes fold scores comparable between your runs.
    df = train_table(cfg)
    df["fold"] = assign_folds(df, cfg["split"]["column"], cfg["split"]["n_folds"])
    if a.fold == "all":
        tr, va = df, df.iloc[:0]                    # everything trains, nothing validates
    else:
        k = int(a.fold)
        tr, va = df[df["fold"] != k], df[df["fold"] == k]
        if a.exclude is not None:               # a measurement: one more fold left out of training, not validated
            tr = tr[tr["fold"] != a.exclude]
        # split.train_fraction (a learning-curve measurement, never a submission): train on that share of
        # the fold's training layouts only, both languages of a layout together, the validation unchanged
        frac = float(cfg["split"].get("train_fraction", 1.0))
        if frac < 1.0:
            layouts = np.sort(tr["layout_id"].unique())
            keep = np.random.default_rng(cfg["seed"] + k).choice(layouts, max(1, round(frac * len(layouts))), replace=False)
            tr = tr[tr["layout_id"].isin(keep)]
            print(f"train_fraction {frac}: {len(keep)} of {len(layouts)} training layouts")
    # Pseudo-labelled test photographs join the training rows when the config
    # names them (src/data.py, pseudo_table); never the validation rows.
    if cfg["split"].get("train_eval_ok_only"):     # the 47 eval_ok = 0 uploads (768 x 1024, heavily downscaled) left out
        tr = tr[tr["eval_ok"] == 1]
    tr = tr.assign(split="train", weight=1.0)
    # data.sample_weights (scripts/sharpness.py): each training photograph counts as much as its kind is
    # common in the test set (domain adaptation on the test pixels); the validation rows are never weighted
    if cfg["data"].get("sample_weights"):
        sw = pd.read_csv(cfg["data"]["sample_weights"]).set_index("image_id")["w"]
        tr["weight"] = tr["image_id"].map(sw).fillna(1.0).to_numpy()
        print(f"sample weights from {cfg['data']['sample_weights']}: "
              f"{tr['weight'].min():.2f} to {tr['weight'].max():.2f}, mean {tr['weight'].mean():.2f}")
    pseudo = pseudo_table(cfg, a.fold)
    if pseudo is not None:
        tr = pd.concat([tr, pseudo.assign(split="test")], ignore_index=True)
    print(f"{name}: {len(tr)} training photographs"
          + (f" ({len(pseudo)} of them pseudo-labelled test photographs)" if pseudo is not None else "")
          + f", {len(va)} validation")

    # --- 3. Data loaders. They read the resized copies written by prepare.py
    # (run it first) and letterbox them to grey squares of image_size, or to
    # upright rectangles when the config sets data.aspect (src/data.py). Only the
    # training loader augments and shuffles; it also drops the last, smaller
    # batch, so that every step's gradient is averaged over the same number of
    # photographs. The generator seeds the shuffling, worker_init the
    # augmentation in each worker process.
    # train.accumulate splits each batch into that many smaller ones whose gradients
    # are summed before the step (a 16-photograph batch as two of 8 on a GPU that
    # cannot hold 16): the same arithmetic as the whole batch, since nothing in the
    # networks depends on the batch size except BatchNorm's statistics.
    accumulate = int(t.get("accumulate", 1))
    if t["batch_size"] % accumulate:
        raise SystemExit(f"train.batch_size {t['batch_size']} is not a multiple of train.accumulate {accumulate}")

    # model.aux: side targets from the training metadata (never inputs; the prediction does not use them):
    # the type size standardised over this run's training rows, the language and the family as class indices;
    # NaN for the pseudo-labelled test photographs, which have no metadata
    aux_w = cfg["model"].get("aux") or {}
    if aux_w:
        sz = tr["size_pt"].astype(float)
        aux_cols = np.stack([((sz - sz.mean()) / sz.std()).to_numpy(),
                             tr["lang"].map({c: i for i, c in enumerate(AUX_CLASSES["lang"])}).astype(float).to_numpy(),
                             tr["family"].map({c: i for i, c in enumerate(AUX_CLASSES["family"])}).astype(float).to_numpy()], 1)
        tr = tr.assign(aux_size=aux_cols[:, 0], aux_lang=aux_cols[:, 1], aux_family=aux_cols[:, 2])
        print(f"side outputs {aux_w} on {int(np.isfinite(aux_cols[:, 0]).sum())} photographs")

    def loader(rows, augment):
        aux = rows[["aux_size", "aux_lang", "aux_family"]].to_numpy() if aux_w and augment else None
        ds = photos(cfg, rows["split"] if "split" in rows else "train", rows["image_id"], rows[TARGET],
                    augment=augment, weights=rows["weight"] if "weight" in rows else None, aux=aux)
        g = torch.Generator().manual_seed(cfg["seed"])
        return DataLoader(ds, batch_size=t["batch_size"] // accumulate if augment else t["batch_size"],
                          shuffle=augment, drop_last=augment,
                          num_workers=t["num_workers"], pin_memory=torch.cuda.is_available(), generator=g,
                          worker_init_fn=worker_init, persistent_workers=t["num_workers"] > 0)

    train_dl = loader(tr, augment=True)
    val_dl = loader(va, augment=False) if len(va) else None

    # --- 4. The network. `prior` sets the output bias so that the untrained
    # network already predicts the training mean. The input statistics are
    # measured on the training photographs of this run only (never on the
    # validation fold) and stored inside the model, so they travel with the
    # checkpoint and predict.py applies exactly the same standardisation.
    dev = device()
    model = build_model(cfg, prior=float(tr.loc[tr["split"] == "train", TARGET].mean()))
    # model.init: the backbone from a checkpoint of the same network trained on another task first (the motion blur
    # ranking of scripts/blur_pretext.py, which never sees a label); the head keeps its fresh start at the prior
    if cfg["model"].get("init"):
        sd = torch.load(cfg["model"]["init"], map_location="cpu", weights_only=False)["state_dict"]
        sd = {k: v for k, v in sd.items() if not k.startswith(("head.", "aux."))}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if unexpected or any(not k.startswith(("head.", "aux.")) for k in missing):
            raise SystemExit(f"model.init {cfg['model']['init']}: not this network ({missing[:3]}, {unexpected[:3]})")
        print(f"backbone from {cfg['model']['init']} ({len(sd)} tensors)")
    if hasattr(model, "in_mean"):                   # a pretrained network brings its own statistics
        mean, std = pixel_stats(photos(cfg, tr["split"], tr["image_id"]))
        model.in_mean.fill_(mean)
        model.in_std.fill_(std)
    model.to(dev)

    # --- 5. Optimiser and schedule. AdamW with decoupled weight decay; the
    # scheduler is stepped after every batch, so `total` counts batches.
    # train.betas (default PyTorch's 0.9, 0.999): lecture 5 starts from beta2 0.95, since the second moment
    # needs about 1 / (1 - beta2) steps to settle and a whole run here is about a thousand
    # train.layer_decay (vision transformers): each block below learns at that fraction of the one above (src/optim.py)
    opt = torch.optim.AdamW(param_groups(model, t["weight_decay"], t["lr"], t.get("backbone_lr", 1.0),
                                         t.get("layer_decay")),
                            lr=t["lr"], betas=tuple(t.get("betas", (0.9, 0.999))))
    total = t["epochs"] * (len(train_dl) // accumulate)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_at(s, total, t["warmup"]))
    # Loss scaling is needed only for float16 (Kaggle's T4); everywhere else the
    # scaler is disabled and these calls are plain backward(), clip and step.
    scaler = grad_scaler(dev, t["amp"])
    # train.ema: an exponential moving average of the weights (and BatchNorm statistics), updated after every
    # step; the average is what is validated, saved and used for prediction. The validation curves jump from
    # epoch to epoch and averaging seeds always helped (rows 9, 23): the error is largely variance, and the
    # average of the last few hundred steps' weights is a cheap ensemble within one run. 0.995: about 200 steps.
    ema = (torch.optim.swa_utils.AveragedModel(
        model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(float(t["ema"])), use_buffers=True)
        if t.get("ema") else None)
    final = (lambda: ema.module) if ema is not None else (lambda: model)

    log = []
    for epoch in range(1, t["epochs"] + 1):
        model.train()                               # BatchNorm uses batch statistics
        start, losses, steps = time.time(), [], len(train_dl) // accumulate
        opt.zero_grad(set_to_none=True)
        for i, batch in enumerate(train_dl):
            if i >= steps * accumulate:             # a leftover part-batch at the end: skipped, as drop_last would
                break
            x, y, w = batch[:3]
            x, y, w = to_device(x, dev), y.to(dev, non_blocking=True), w.to(dev, non_blocking=True)
            # The forward pass in bfloat16 where the GPU supports it (faster,
            # half the memory); the loss in full precision.
            with autocast(dev, t["amp"]):
                if aux_w:
                    logit, side = model.forward_aux(x)
                else:
                    logit = model(x)
            # MSE on the sigmoid of the logit (src/loss.py): the prediction
            # stays in [0, 1] like the label, the loss is the square of the metric.
            main = loss_fn(logit, y, w, t.get("loss", "mse"))
            loss = main + aux_loss(side, batch[3].to(dev), aux_w) if aux_w else main
            if t.get("rank_weight"):                # train.rank_weight: pairwise ranking within the batch (src/loss.py)
                loss = loss + float(t["rank_weight"]) * rank_loss(logit, y)
            scaler.scale(loss / accumulate).backward()
            # the squared error of the prediction for the log, whatever the training loss and the side
            # outputs (train_rmse stays an RMSE)
            losses.append(main.item() if t.get("loss", "mse") == "mse" else loss_fn(logit.detach(), y, w).item())
            if (i + 1) % accumulate:
                continue
            scaler.unscale_(opt)
            # Clipping the gradient norm at 1 stops a single bad batch from
            # making a huge step; in a normal step it does nothing.
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            if ema is not None:
                ema.update_parameters(model)
            opt.zero_grad(set_to_none=True)
        # train_rmse is measured on augmented photographs while the weights were
        # still changing, so it is only a rough guide; val_rmse (fold runs) is
        # computed after the epoch on every photograph of the held-out fold.
        row = {"epoch": epoch, "train_rmse": math.sqrt(np.mean(losses)),
               "seconds": round(time.time() - start)}
        if val_dl is not None:
            row["val_rmse"] = rmse(va[TARGET], predict(final(), val_dl, t["amp"]))
        log.append(row)
        tracking.log({**row, "lr": sched.get_last_lr()[0]})
        print("  " + "  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}"
                               for k, v in row.items()), flush=True)

    # --- 6. Outputs. The model after the last epoch is kept, never the epoch
    # with the best validation score: picking the best epoch on the fold you
    # report would flatter the score, and the `all` run has no fold to pick on.
    # The config goes into the checkpoint, so predict.py rebuilds the same
    # network and image size from the checkpoint alone.
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"config": cfg, "state_dict": final().state_dict(), "fold": a.fold},
               out / f"{name}.pt")
    pd.DataFrame(log).to_csv(out / f"{name}_log.csv", index=False)
    summary = {}
    if val_dl is not None:
        # One row per validation photograph: label, prediction and the columns
        # you need for error analysis. Pool the four folds' files for the
        # out-of-fold RMSE in EXPERIMENTS.md.
        p = predict(final(), val_dl, t["amp"])
        res = va[["image_id", TARGET, "eval_ok", "family"]].assign(pred=p)
        res.to_csv(out / f"{name}_val.csv", index=False)
        # The reported score leaves out the 47 photographs with eval_ok = 0,
        # uploaded heavily downscaled (fine for training, not for measuring;
        # lab 3). The per-epoch val_rmse above counts them all, so the two
        # differ slightly.
        ok = res["eval_ok"] == 1
        summary = {"val_rmse_eval_ok": rmse(res.loc[ok, TARGET], res.loc[ok, "pred"]), "n_eval_ok": int(ok.sum())}
        print(f"{name}: validation RMSE {summary['val_rmse_eval_ok']:.4f} "
              f"on {summary['n_eval_ok']} photographs (eval_ok)")
    tracking.finish(summary)
    print(f"-> {out / (name + '.pt')}")


if __name__ == "__main__":
    main()
