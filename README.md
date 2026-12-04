# Snap or Retake: predicting how much text OCR loses on a phone photograph

Neptun code `c9n6zk`. The semester project of the BME VIK Deep Learning course (VITMMA19, 2026
autumn): one number per photograph, `usability = 1 − clip(CER, 0, 1)`, the character error rate of
Tesseract on the page, scored by RMSE on the private Kaggle leaderboard of the competition
*Snap or Retake: Document Photo Usability*.

**The selected submission** is the mean of several ConvNeXt-small networks that differ only in their
random seed, each trained on grey, upright 768 px photographs plus the pseudo-labelled test
photographs, and predicted together with the mirror image of each page. Its out-of-fold RMSE on the
four `group_strict` folds is **0.1123** (three seeds) against the reference solution's 0.194; its
public leaderboard score is **0.1255** (the reference: 0.216). The chain of validated changes that
leads to it is in [`EXPERIMENTS.md`](EXPERIMENTS.md); every row there has a config in
[`configs/`](configs/) that reproduces its numbers.

The repository started from the course's reference solution (lab 4's small network trained from
scratch); everything on top of it is listed below, and the history of this repository shows the
order it was built in.

## What the model is, and how it got there

| step | change | out-of-fold RMSE |
|---|---|---|
| 0 | the reference: lab 4's 25 k-weight network, grey 768 px squares, 12 epochs | 0.1968 |
| 1, 4 | more epochs (16, then 24) | 0.1882 |
| 6, 7 | a pretrained ImageNet ResNet-18 at 512 px, the new head at a higher learning rate than the backbone | 0.1449 |
| 8 | 768 px | 0.1405 |
| 9 | an upright 3:4 canvas instead of the square (landscape photographs turned upright), 1024 px | 0.1397 |
| 10 | test-time augmentation: the mean over the page and its left-right mirror | 0.1384 |
| 12, 13 | ConvNeXt-tiny in place of ResNet-18, at 768 px (1024 px is worse for it) | 0.1186 |
| 15 | the 1628 unlabelled test photographs join the training rows with labels predicted by the fold's own models, at half weight | 0.1152 |
| 17 | ConvNeXt-small in place of ConvNeXt-tiny | 0.1133 |
| 23 | the mean of the seeds of step 17 (the ensemble) | 0.1123 |

Rows 2, 3, 5, 11, 14, 16, 18–22 of the log are the changes that did not help: wider or more
regularised small networks, a stronger augmentation set (a window of the canvas and the page
upside down: both took away something the label sees), EfficientNet-V2-S, more epochs or full weight
with the pseudo-labels, colour input, a second round of pseudo-labels, multi-scale TTA.

**Why these choices.** The label comes from Tesseract reading the page after the labelling pipeline
rectified it by its corner markers, so the angle of the photograph is not in the label, but fine
blur, noise and missing text are: pixels matter, and a page that fills the input instead of a
quarter of it being grey border matters. An ImageNet-pretrained ConvNeXt sees that fine structure
far better than a ResNet-18 of a third its size, and better at 768 px than at 1024 px, where a 7.5 pt
line of text is twice the size the network knows. The test pages are new layouts: labels predicted on
them by models that never saw the fold being validated teach the network what those pages look like
without any true label, and keep the out-of-fold score honest. Several seeds of the same recipe,
averaged, cancel a good part of the noise of one run, which on this data is about 0.002 of RMSE
between seeds and up to 0.01 on a single fold.

**What the model does at prediction time.** Nothing but its own frozen weights on the one photograph:
the grey image letterboxed upright at 768 px, the network, the same for the mirror image, the mean of
the two, the mean over the seeds. No OCR, no other test image, no metadata.

## Setting it up

```
data/raw/train.csv                the labels and the grouping columns (the course's training dataset)
data/raw/train/                   1841 training photographs
data/raw/test/                    1628 test photographs (the competition's Data tab)
data/raw/sample_submission.csv    the image_id of every test photograph
```

Nothing under `data/` goes into git. The training dataset also holds `train_annotations.csv` and
`train_consensus.csv` (the human ratings of lab 2); they are not used by the model.

**Natively** (what this repository was developed on: an Apple M5 Pro, 64 GB, macOS):

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt torch==2.15.0 torchvision==0.29.2
cp .env.example .env                      # WANDB_API_KEY, or WANDB_MODE=disabled
set -a; . ./.env; set +a; export PYTHONPATH=.
.venv/bin/python scripts/check_env.py
.venv/bin/python -m src.prepare           # 1024 px copies of every photograph, once (~3 min)
```

`src/config.py` picks CUDA, then the Mac GPU (MPS), then the CPU; `DL_DEVICE=cpu` forces a choice.
Mixed precision is bfloat16 on CUDA Ampere+ and on MPS (torch 2.5 or newer), float16 with loss
scaling on an older CUDA GPU such as Kaggle's T4, full precision on the CPU. On torch 2.4 (the
course's Docker image) MPS runs in full precision.

**In Docker**, as in the labs: `docker compose build`, then every command below as
`docker compose run --rm dev python ...` (with `docker-compose.gpu.yml` for an NVIDIA GPU).

**On Kaggle's T4 GPUs**, where every ConvNeXt run of the log was trained (two folds at a time, one
per GPU; the depthwise convolutions of ConvNeXt are ten times slower on the Mac GPU):
[`kaggle/push.sh`](kaggle/push.sh) uploads the committed code as a private Kaggle dataset and starts
[`kaggle/run.py`](kaggle/run.py) as a private script kernel; [`kaggle/fetch.sh`](kaggle/fetch.sh)
waits for it and brings the checkpoints, validation files and test predictions back. Settings in
`kaggle/kaggle.env` (template: `kaggle/kaggle.env.example`): the Kaggle user, the training dataset
(a private copy of the course's), and optionally a dataset with torchvision's ImageNet weights.

## Reproducing the selected submission

**From the released checkpoints.** The checkpoints behind the submission are the fold models of
the seeds listed in `EXPERIMENTS.md` under *Selected submission*, 4 per seed, about 198 MB each;
their download links and SHA-256 checksums are in [The checkpoints](#the-checkpoints) below. Put each
seed's four `.pt` files into `models/<seed folder>/` and run:

```bash
for s in convnext_small_768_rect_pl convnext_small_768_rect_pl_s7 convnext_small_768_rect_pl_s11; do
    .venv/bin/python -m src.predict models/$s/*_fold?_*.pt --tta hflip --out submissions/${s}_tta.csv
done
.venv/bin/python scripts/blend.py models/convnext_small_768_rect_pl_tta models/convnext_small_768_rect_pl_s7_tta \
    models/convnext_small_768_rect_pl_s11_tta \
    --submissions submissions/convnext_small_768_rect_pl_tta.csv submissions/convnext_small_768_rect_pl_s7_tta.csv \
    submissions/convnext_small_768_rect_pl_s11_tta.csv --out submissions/blend_small_pl_s42_s7_s11_tta.csv
.venv/bin/python scripts/check_submission.py submissions/blend_small_pl_s42_s7_s11_tta.csv
```

`src.predict` averages the four fold models of a seed and, with `--tta hflip` (the default of these
configs' `predict.tta`), each photograph with its mirror; `scripts/blend.py` averages the seeds with
equal weights (its `models/*_tta` folders hold the validation predictions it reports the out-of-fold
RMSE from; `kaggle/fetch.sh` writes them, `scripts/tta_val.py` recomputes them).

**From scratch.** Each seed is four fold runs of one config, on Kaggle
(`kaggle/push.sh configs/<config>.yaml models/<folder>`) or locally
(`scripts/folds.sh configs/<config>.yaml models/<folder>`: the checks of `scripts/sanity.py`, the four
folds, `scripts/oof.py`). The configs:

| seed folder | config |
|---|---|
| `models/convnext_small_768_rect_pl` | `configs/convnext_small_768_rect_pl.yaml` (row 17) |
| `models/convnext_small_768_rect_pl_s7` | `configs/convnext_small_768_rect_pl_s7.yaml` |
| `models/convnext_small_768_rect_pl_s11` | `configs/convnext_small_768_rect_pl_s11.yaml` |

They train on the training rows plus the test photographs labelled by
`pseudo/blend2_fold{fold}.csv`: for fold k, the mean of the ConvNeXt-tiny and ConvNeXt-small models
of rows 13 and 14 trained without fold k, each photograph predicted with its mirror. Those files are
committed; to regenerate them, train rows 13 and 14 (`configs/convnext_tiny_768_rect.yaml`,
`configs/convnext_small_768_rect.yaml`), predict the test set with each fold checkpoint
(`python -m src.predict <checkpoint> --tta hflip --out pseudo/<name>_fold<k>.csv`) and average the
two models per fold. A run on one GPU differs from the logged numbers by the usual device and seed
noise (about 0.002 of out-of-fold RMSE).

## The checkpoints

The twelve fold models behind the selected submission are the assets of the GitHub release
[`v1.0`](https://github.com/c9n6zk/snap-or-retake/releases/tag/v1.0) of this repository
(`https://github.com/c9n6zk/snap-or-retake/releases/download/v1.0/<file>`), about 189 MB each. Download each into the folder in the first column and check
it against its SHA-256 (`shasum -a 256 <file>`); then the commands of the previous section rebuild
the submission.

| file | bytes | SHA-256 |
|---|---|---|
| `models/convnext_small_768_rect_pl/convnext_small_768_fold0_seed42.pt` | 197,952,287 | `b79760aeb5a61c4548ea13b6fba51e252a3f46a67b969454b6b81f6380befc56` |
| `models/convnext_small_768_rect_pl/convnext_small_768_fold1_seed42.pt` | 197,952,287 | `069d0263ea15b145d604935a9129fee225c9df0ef0fef786e137cea16b023a9c` |
| `models/convnext_small_768_rect_pl/convnext_small_768_fold2_seed42.pt` | 197,952,287 | `1b7a688ff22361eb4968fb3cce7af838082126fa833f9dd380d0345caadb40ae` |
| `models/convnext_small_768_rect_pl/convnext_small_768_fold3_seed42.pt` | 197,952,287 | `2c7248b6abd5c833f12cfc40af16e46b47894f4b8928da0f9be77588feed3f35` |
| `models/convnext_small_768_rect_pl_s7/convnext_small_768_fold0_seed7.pt` | 197,951,937 | `9dc9f84aada508bac58880798860edbec0b83bd4bf33f265941d79570f3ddb70` |
| `models/convnext_small_768_rect_pl_s7/convnext_small_768_fold1_seed7.pt` | 197,951,937 | `24a6ee00e80df73742eb4c28ef0cef411332fdcfb36540ae9aed058e65d87abd` |
| `models/convnext_small_768_rect_pl_s7/convnext_small_768_fold2_seed7.pt` | 197,951,937 | `f55cc14073b46224747b473048b0ad64b202614eeb882adf8076c73661be0115` |
| `models/convnext_small_768_rect_pl_s7/convnext_small_768_fold3_seed7.pt` | 197,951,937 | `272dd2b8e30f7e3a489f621a5b51aa402c05888fe30fbfc4e8fae87fe4dd0f77` |
| `models/convnext_small_768_rect_pl_s11/convnext_small_768_fold0_seed11.pt` | 197,952,287 | `7b3e0b200992d1d914ce9e0a0ef7daeff22cb12ef48943955ad382874eb82be0` |
| `models/convnext_small_768_rect_pl_s11/convnext_small_768_fold1_seed11.pt` | 197,952,287 | `25ba9a529dcac03728a18006044fd0757294db8bc369402a25b6c57b46838e41` |
| `models/convnext_small_768_rect_pl_s11/convnext_small_768_fold2_seed11.pt` | 197,952,287 | `c277857bc22a19f9650c22371d7ac751fbfa4b4048ef58062019d58820461be1` |
| `models/convnext_small_768_rect_pl_s11/convnext_small_768_fold3_seed11.pt` | 197,952,287 | `7d33b11136cab9a3360937d02dd2c2ab57ddc184a2894272b646ddc9f081e774` |

Each checkpoint holds its config, so `src.predict` rebuilds the network and the input size from
the file alone; the three seeds' configs are in `configs/` as listed above.

## Validating a change

Train on three folds and score the fourth, for all four folds, and compare the pooled out-of-fold
RMSE of the `eval_ok` photographs, never the leaderboard:

```bash
scripts/folds.sh configs/my_try.yaml models/my_try          # checks, folds 0-3, out-of-fold RMSE
python scripts/tta_val.py models/my_try --config configs/my_try.yaml --out models/my_try_tta   # with the config's TTA
python scripts/blend.py models/a_tta models/b_tta [--fit]   # an ensemble's out-of-fold RMSE
```

The folds are the six `group_strict` units dealt into four folds (`src/data.py`, `assign_folds`): no
page, layout or photographer is on both sides. The seed noise measured on this data: about 0.002 of
pooled RMSE, up to 0.01 on one fold, so a change that moves the pooled score by less than that on a
single seed is not a result.

## What is where

| file | what |
|---|---|
| `configs/*.yaml` | one file per row of the log and per ensemble member; every number that changes a result |
| `src/data.py` | the tables, the folds, the resize cache, the upright canvas, the label-safe augmentation, the pseudo-labelled rows |
| `src/model.py` | lab 4's small network; the pretrained ResNet, EfficientNet and ConvNeXt backbones with the same head |
| `src/train.py` | one run: a fold or all photographs; mixed precision, gradient accumulation, the pseudo-labelled rows |
| `src/loss.py`, `src/optim.py`, `src/evaluate.py` | the (weighted) MSE on the sigmoid, the parameter groups and schedule, the predictions with TTA |
| `src/predict.py` | checkpoints in, a submission out (`--tta`, `--sizes`) |
| `src/prepare.py` | the resize cache (`cache_size` 1024, or 2048 for the originals copied unchanged) |
| `scripts/folds.sh`, `scripts/oof.py`, `scripts/tta_val.py`, `scripts/blend.py` | the four folds of a config, their pooled RMSE, the same with TTA, ensembles |
| `scripts/sanity.py`, `scripts/check_submission.py`, `scripts/check_env.py`, `scripts/check_lab6.py` | the checks |
| `scripts/errors.py` | where a model is wrong: errors by label, family, language, type size, the share a per-page or per-photographer bias explains, the worst photographs; two experiments side by side |
| `kaggle/` | the Kaggle T4 lane: push a config, fetch its results |
| `pseudo/` | the fold models' test predictions and the pseudo-label files built from them |
| `EXPERIMENTS.md` | the log: every change, its reason, its four folds, kept or not |
