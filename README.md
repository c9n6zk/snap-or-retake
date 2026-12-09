# Snap or Retake: predicting how much text OCR loses on a phone photograph

Neptun code `c9n6zk`. The semester project of the BME VIK Deep Learning course (VITMMA19, 2026
autumn): one number per photograph, `usability = 1 − clip(CER, 0, 1)`, the character error rate of
Tesseract on the page, scored by RMSE on the private Kaggle leaderboard of the competition
*Snap or Retake: Document Photo Usability*.

**The selected submission** finds the sheet of paper in the photograph with corner detectors of its
own, warps the sheet to a flat A4 page (the course's labelling pipeline did the same with the corner
markers, which are painted out of the released photographs), and averages 107 networks: 92 fold
models of 23 experiments and 15 models of the same recipes trained on every photograph, half and
half. Twenty of the 23 experiments read the flattened sheet, each over the sheets of two detectors
(the DINO networks over three), so that no one detector's error is every network's; seven tenths of
the weight is on the self-supervised vision transformers DINOv2 and DINOv3. Its out-of-fold RMSE on
the four `group_strict` folds is **0.0904** (the reference solution: 0.194); weighted to the test
set's page sizes, which predicted the public scores, 0.0936. Its public leaderboard score is
**0.1024** (the reference: 0.216; 6th place on 2026-12-09). The recipe is
[`configs/blend21.yaml`](configs/blend21.yaml);
the chain of validated changes that leads to it is in [`EXPERIMENTS.md`](EXPERIMENTS.md), and every
row there has a config in [`configs/`](configs/) that reproduces its numbers.

The repository started from the course's reference solution (lab 4's small network trained from
scratch); everything on top of it is listed below, and the history of this repository shows the
order it was built in. The first version handed in (step 23 below: three ConvNeXt-small networks on
the photograph, out of fold 0.1123, public 0.1255) is the release
[`v1.0`](https://github.com/c9n6zk/snap-or-retake/releases/tag/v1.0) and the tag of the same name.

## What the model is, and how it got there

| step | change | out-of-fold RMSE |
|---|---|---|
| 0 | the reference: lab 4's 25 k-weight network, grey 768 px squares, 12 epochs | 0.1968 |
| 1, 4 | more epochs (16, then 24) | 0.1882 |
| 6, 7 | a pretrained ImageNet ResNet-18 at 512 px, the new head at a higher learning rate than the backbone | 0.1449 |
| 8 | 768 px | 0.1405 |
| 9, 10 | an upright 3:4 canvas at 1024 px instead of the 768 px square; test-time augmentation with the left-right mirror | 0.1384 |
| 12, 13 | ConvNeXt-tiny in place of ResNet-18, at 768 px | 0.1186 |
| 15, 17 | the unlabelled test photographs in the training rows with labels predicted by the fold's own models, at half weight; ConvNeXt-small | 0.1133 |
| 23 | three seeds of step 17 (release `v1.0`) | 0.1123 |
| 42 | **the sheet**: a corner detector finds the page, the photograph is warped to a flat 1024 × 1448 A4 and the network reads that | 0.1039 |
| 46 | without the pseudo-labelled test photographs | 0.1020 |
| 52 | binary cross-entropy against the label instead of the squared error | 0.1015 |
| 62 | DINOv2 ViT-B/14, a self-supervised vision transformer, in place of ConvNeXt-small | 0.0980 |
| 65 | layer-wise learning-rate decay (each block 0.75 of the one above) | 0.0938 |
| 71 | the ensemble below: 23 experiments, six network families, plus the all-data models at half | 0.0910 |
| 77, 80 | every sheet network over two rectifications, the heatmap detector's sheet and a corner regressor's, averaged | 0.0907 |
| 81 | the DINO networks over a third: the heatmap detector at 640 px instead of 384 | 0.0904 |

The other rows of the log are changes that did not help, members of the ensemble, and two
measurements. Among the changes that did not help: wider or more regularised small networks
(rows 2, 3, 5), stronger augmentation (rows 11 and 51: a window of the canvas, the page upside down,
perturbed corners: each took away something the label sees), more epochs, full weight or a second
round for the pseudo-labels, colour input and multi-scale TTA (rows 18–22), windows at the camera's
native resolution beside the global view (row 24), attention pooling, multi-level pooling and a
distribution head (rows 25, 35, 36), a first layer at twice the resolution (rows 26–27), training
weighted to the test set's sharpness (row 28), ImageNet-12k weights (row 30), metadata as side
outputs (row 31), weight averaging (row 33), cleaner corner labels and illumination flattening for
the sheet (rows 53–54, 56), and the large SigLIP 2 ViT-L (row 61). The measurements: the learning
curve (row 32: twice the training pages are worth about 0.017) and a fold ensemble against one model
on more data (row 37: the mean of both beats either, which is why the all-data models join the fold
models instead of replacing them).

**Why these choices.** The label is Tesseract's error on the page after the labelling pipeline
rectified it from its corner markers (lab 1; `practices/001.md`, section 3): the angle of the
photograph, the background and the size of the sheet in the frame are not in the label, but fine
blur, noise and missing text are. Rectifying the sheet the same way gives the network only what the
label sees, at one scale, with the text filling the input. The markers are painted out, so the
corners are learned (`src/sheet.py`): a ResNet-18 with four heatmaps on a small feature pyramid, each
corner the expectation of its map, trained on outlines that `scripts/sheet_labels.py` derives for the
training photographs (for each page, the sharpest photograph whose outline a threshold-and-quadrilateral
search finds cleanly is the reference; every other photograph of the page is registered to it with
SIFT and a RANSAC homography). Held out by fold, its corner error is 2.2 % of the long side at the
median. That alone took ResNet-18 from 0.1417 to 0.1129 and ConvNeXt-small from 0.1133 to 0.1039 (rows
38, 40, 42); a detector that never saw fold 0 scores the same on fold 0 (0.1056 against 0.1050), so
the gain is not a leak.

The test set is harder than the training set in a way the folds do not show: its sheets are smaller
in the frame (41 % of the test photographs fall into the smallest fifth of the training pages), and
there every network errs most. `scripts/sheet_geometry.py` measures each photograph's page size from
the detected corners and weights the out-of-fold errors to the test set's distribution of it; times
the ratio of one earlier submission it predicted the next two public scores within 0.0006 (rows 66,
69), and it was the second
yardstick for choosing members and weights. It is computed from one number per photograph, used to
compare models, and never reaches a model. On the small pages the self-supervised transformers were
the best eyes: DINOv2 was pretrained with blur among its augmentations, so its features keep track of
sharpness; and at 1024 px a transformer's patch covers two or three characters of the sheet, which
helped most on the small pages (rows 62–70).
Layer-wise learning-rate decay, the usual way to fine-tune a pretrained ViT, keeps the general low
layers close to what they learned (row 65). Binary cross-entropy keeps the gradient at the ends of
the scale, where the squared error of a sigmoid fades (rows 29, 41, 52). The pseudo-labels that
helped on the photograph were dropped on the sheet: a network trained on them repeats them on the
test photographs, so they carried the photograph models' errors into the sheet models' test
predictions (rows 42–46).

**Several detectors, and an honest yardstick for them** (rows 77, 80, 81). When every network reads
the sheet of one detector, the ensemble cannot average away that detector's errors; averaging each
network over the sheets of two or three detectors can. Measuring it takes care: the detectors were
trained on every training photograph, so on the folds they rectify the validation photographs better
than they will any test photograph. On fold 0, DINOv2 with layer decay scores 0.1001 on the sheet of
the detector that saw those photographs and 0.1049 on the sheet of one trained without them.
Detectors trained without fold 0 give fold 0 the view the test set gets (`scripts/honest_views.py`):
there a third detector, the same heatmap network at 640 px instead of 384, lowered the nine DINO
fold members' blend by 0.0016 (90 % interval 0.0005 to 0.0030), although it finds the corners no
better on average. The ordinary out-of-fold score barely moved (0.0907 to 0.0904); the public score
went from 0.1027 to 0.1024, and the second detector had taken it from 0.1043 to 0.1027.

**The ensemble** ([`configs/blend21.yaml`](configs/blend21.yaml), rows 71, 72, 80 and 81). Each family has the same
share in both parts; within a family the weight is split by recipe, and equally between the seeds of
a recipe. The weights were set by hand, by family, from the plain and the test-weighted out-of-fold
scores; non-negative weights fitted out of fold give the same score (row 66), so they are not
overfitted to the folds.

| family | input | fold experiments | all-data models | share |
|---|---|---|---|---|
| DINOv2 ViT-B/14 with registers (timm `vit_base_patch14_reg4_dinov2.lvd142m`) | sheet, 768 and 1024 px | 6 | 4 | 49 % |
| DINOv3 ViT-B/16 (timm `vit_base_patch16_dinov3.lvd1689m`) | sheet, 768 and 1024 px | 3 | 2 | 22 % |
| ConvNeXt-small (torchvision, ImageNet) | sheet, 768 px | 4 | 3 | 10 % |
| SigLIP 2 ViT-B/16 (timm `vit_base_patch16_siglip_gap_512.v2_webli`) | sheet, 768 and 1024 px | 4 | 2 | 10 % |
| EfficientNet-V2-S (torchvision, ImageNet) | sheet, 768 and 1024 px | 3 | 3 | 5 % |
| ConvNeXt-small with pseudo-labels (step 23) | photograph, 768 px | 3 | 1 | 5 % |

**What the model does at prediction time.** Nothing but its own frozen weights on the one
photograph: three corner detectors read its 1024 px copy (the heatmap network at 384 and at 640 px,
the corner regressor) and each gives four corners, the photograph is warped by each to a
1024 × 1448 A4 with a 5 % margin, and each network reads those sheets (the DINO networks all three,
the other sheet networks the first two) in grey at its own size (or, for the three photograph
members, the photograph letterboxed on an upright canvas), each also mirrored, the mean of them all;
then the fixed weights of the recipe. No OCR, no
other test image, no metadata, no network access (`src/model.py`, `load_checkpoint`, builds every
network without downloading anything and loads its weights from the checkpoint).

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
.venv/bin/python -m src.prepare --config configs/dinov2_b14_768_sheet2_bce.yaml   # every photograph rectified
                                          # with models/sheet/heat.pt into data/work/sheet2/{train,test}_1448
.venv/bin/python -m src.sheet rectify --weights models/sheet/sheet.pt --work data/work/sheet    # the second
                                          # view: the corner regressor's sheet
.venv/bin/python -m src.sheet rectify --size 640 --weights models/sheet/heat640.pt --work data/work/sheet13
                                          # the third: the heatmap detector at 640 px
```

The rectification needs the corner detectors, `models/sheet/heat.pt`, `sheet.pt` and `heat640.pt`: from the release (see
[The checkpoints](#the-checkpoints)) or trained anew (see [From scratch](#from-scratch)).
`src/config.py` picks CUDA, then the Mac GPU (MPS), then the CPU; `DL_DEVICE=cpu` forces a choice.
Mixed precision is bfloat16 on CUDA Ampere+ and on MPS (torch 2.5 or newer), float16 with loss
scaling on an older CUDA GPU such as Kaggle's T4, full precision on the CPU. The timm backbones
download their public pretrained weights from the Hugging Face hub when a training run starts.

**In Docker**, as in the labs: `docker compose build`, then every command below as
`docker compose run --rm dev python ...` (with `docker-compose.gpu.yml` for an NVIDIA GPU).

**On rented or free GPUs.** The transformers and ConvNeXts were trained away from the laptop (the
header comment of each config says where), all from the committed code, with the same configs:

- Kaggle's T4s, two folds at a time: [`kaggle/push.sh`](kaggle/push.sh) uploads the committed code as
  a private Kaggle dataset and starts [`kaggle/run.py`](kaggle/run.py) as a private script kernel;
  [`kaggle/fetch.sh`](kaggle/fetch.sh) waits for it and brings the checkpoints, validation files and
  test predictions back. Settings in `kaggle/kaggle.env` (template: `kaggle/kaggle.env.example`): the
  Kaggle user, the training dataset (a private copy of the course's), the detector's weights.
- Modal's L4s, the four folds at once: [`kaggle/modal_app.py`](kaggle/modal_app.py) (the rectified
  sheets uploaded once to a private volume; usage in its docstring).
- Colab: [`kaggle/colab_worker.ipynb`](kaggle/colab_worker.ipynb) runs a queue that
  [`kaggle/colab.sh`](kaggle/colab.sh) fills from the laptop.
- Lightning AI Studios: [`kaggle/lightning_run.py`](kaggle/lightning_run.py), the Modal runner's twin.

## Reproducing the selected submission

### From the released checkpoints

<!-- TODO (release v2.0): fill in the asset count, size and the fetch script once the release is up. -->

Put the checkpoints into `models/` as [The checkpoints](#the-checkpoints) describes, rectify the
photographs with the three released detectors (the rectification lines of the setup above), then:

```bash
.venv/bin/python scripts/final_blend.py configs/blend21.yaml --predict
.venv/bin/python scripts/check_submission.py submissions/blend21_all50_tta.csv
```

`--predict` first writes every member's test prediction anew (`src.predict` with its four fold
models, or its all-data model, on each of its sheets and their mirror images), then scores the fold
blend out of fold (0.0904, test-weighted 0.0936) if the members' validation files are in
`models/<x>_tta/`, `_ttav/` and `_ttav3/` (they are in
the release too; without them the scoring is skipped), and writes the three files of the recipe: the fold blend, the all-data blend and their
half-and-half mix, `submissions/blend21_all50_tta.csv`. From the uploaded member predictions the
script rebuilds the uploaded file byte for byte; predictions made anew on another GPU or in another
precision differ by floating-point noise (about 1e-3 per photograph).

### From scratch

1. **The corner detector.** `python scripts/sheet_labels.py` (the corners of 1292 training
   photographs of 49 pages, by registration, into `data/work/sheet/corners.csv`), then
   `python -m src.sheet train --kind heat --out models/sheet/heat.pt` (with `--holdout 0` it reports
   the corner error on a held-out fold instead), the corner regressor
   `python -m src.sheet train --kind regress --out models/sheet/sheet.pt` and the heatmap detector at
   640 px `python -m src.sheet train --size 640 --out models/sheet/heat640.pt`. Then the rectification
   lines of the setup.
2. **Each member of the recipe.** A fold member `<x>_tta` is `configs/<x>.yaml` trained on the four
   folds, its validation files with TTA, and its test prediction:
   ```bash
   scripts/folds.sh configs/<x>.yaml models/<x>          # the checks of scripts/sanity.py, folds 0-3, out-of-fold RMSE
   python scripts/tta_val.py models/<x> --tta hflip --out models/<x>_tta
   python -m src.predict models/<x>/*_fold?_*.pt --tta hflip --out submissions/<x>_tta.csv
   ```
   A member over two or three sheets, `<x>_ttav` or `<x>_ttav3`, adds them to both commands:
   `--views data/work/sheet` or `--views data/work/sheet data/work/sheet13`, and `--out` with its name.
   An all-data member `<x>_all_all` is the same config on every photograph:
   ```bash
   python -m src.train --fold all --config configs/<x>.yaml --out models/<x>_all
   python -m src.predict models/<x>_all/*_foldall_*.pt --tta hflip --out submissions/<x>_all_all.csv
   ```
   On Kaggle, Modal, Colab or Lightning the runners above do the same and fetch the same files.
   The photograph members (`convnext_small_768_rect_pl*`) train with the pseudo-labelled test
   photographs of `pseudo/blend2_fold{fold}.csv` (committed): for fold k, the mean of the
   ConvNeXt-tiny and ConvNeXt-small photograph models of rows 13 and 14 trained without fold k; for
   the all-data model, `pseudo/blend2_foldall.csv`.
3. **The blend.** `python scripts/final_blend.py configs/blend21.yaml`.

A run on another GPU differs from the logged numbers by the usual device and seed noise: about 0.002
of out-of-fold RMSE for a ConvNeXt, 0.003 for DINOv2, 0.0035 for ResNet-18.

## The checkpoints

<!-- TODO (release v2.0): the asset list with sizes and SHA-256, the download script, the total size. -->

The 107 networks of the selected submission and its three corner detectors (`models/sheet/heat.pt`,
`sheet.pt`, `heat640.pt`) are the
assets of the GitHub release `v2.0` of this repository. Each checkpoint holds its config, so
`src.predict` rebuilds the network and its input from the file alone. The twelve checkpoints of the
first version are the assets of the release
[`v1.0`](https://github.com/c9n6zk/snap-or-retake/releases/tag/v1.0), listed with their SHA-256 in
the README of the tag `v1.0`.

## Validating a change

Train on three folds and score the fourth, for all four folds, and compare the pooled out-of-fold
RMSE of the `eval_ok` photographs, never the leaderboard:

```bash
scripts/folds.sh configs/my_try.yaml models/my_try          # checks, folds 0-3, out-of-fold RMSE
python scripts/tta_val.py models/my_try --tta hflip --out models/my_try_tta
python scripts/oof.py models/my_try_tta --weights data/work/test_weights_sheet.csv   # also test-weighted by page size
python scripts/blend.py models/a_tta models/b_tta [--fit]   # an ensemble's out-of-fold RMSE
python scripts/final_blend.py configs/<recipe>.yaml --score # a recipe's fold blend
python scripts/honest_views.py configs/<recipe>.yaml --views ...  # a change to the rectification, on fold 0 as
                                                            # detectors that never saw it see it (its docstring)
```

The folds are the six `group_strict` units dealt into four folds (`src/data.py`, `assign_folds`): no
page, layout or photographer is on both sides. The 47 `eval_ok = 0` photographs are trained on but
never scored. The seed noise measured on this data: about 0.002 of pooled RMSE for ConvNeXt, 0.003
for DINOv2, up to 0.01 on one fold, so a change that moves the pooled score by less than that on a
single seed is not a result. `data/work/test_weights_sheet.csv` comes from
`python scripts/sheet_geometry.py --work data/work/sheet2` (after the rectification).

## What is where

| file | what |
|---|---|
| `configs/*.yaml` | one file per row of the log and per ensemble member; `configs/blend*.yaml` the recipes of the submissions |
| `src/sheet.py` | the corner detectors (`SheetHeat`, and `SheetNet`, the corner regressor), their training at any input size (`--size`), the rectification to A4 |
| `src/data.py` | the tables, the folds, the resize cache, the upright canvas, the label-safe augmentation, the pseudo-labelled rows |
| `src/model.py` | lab 4's small network; the torchvision ResNet, EfficientNet and ConvNeXt backbones and the timm ViTs (`TokenMap`: patch tokens back on their grid) with the same head |
| `src/train.py` | one run: a fold or all photographs; mixed precision, gradient accumulation, the pseudo-labelled rows |
| `src/loss.py`, `src/optim.py`, `src/evaluate.py` | the losses (weighted MSE or BCE on the sigmoid), the parameter groups with layer-wise decay and the schedule, the predictions with TTA |
| `src/predict.py` | checkpoints in, a submission out (`--tta`, `--sizes`) |
| `src/prepare.py` | the resize cache, or with a `data.sheet` config the rectified sheets |
| `scripts/sheet_labels.py`, `scripts/sheet_geometry.py` | the detector's training corners; the page size of every photograph and the test weights for the out-of-fold score |
| `scripts/folds.sh`, `scripts/oof.py`, `scripts/tta_val.py`, `scripts/blend.py` | the four folds of a config, their pooled RMSE, the same with TTA, ensembles |
| `scripts/final_blend.py`, `scripts/mix.py` | a recipe's fold blend, all-data blend and submission; a weighted mean of submission files |
| `scripts/honest_views.py` | a recipe's fold blend on fold 0 rectified by detectors that never saw it |
| `scripts/sanity.py`, `scripts/check_submission.py`, `scripts/check_env.py`, `scripts/check_lab6.py` | the checks |
| `scripts/errors.py`, `scripts/sharpness.py` | where a model is wrong (by label, family, language, type size, sharpness; per-page and per-photographer bias; the worst photographs); the native-resolution sharpness of every photograph |
| `kaggle/` | the GPU lanes away from the laptop: Kaggle, Modal, Colab, Lightning AI |
| `pseudo/` | the fold models' test predictions and the pseudo-label files built from them |
| `EXPERIMENTS.md` | the log: every change, its reason, its four folds, kept or not |
