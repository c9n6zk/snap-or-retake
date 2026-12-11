# Snap or Retake: predicting how much text OCR loses on a phone photograph

Neptun code `c9n6zk`. The semester project of the BME VIK Deep Learning course (VITMMA19, 2026
autumn): one number per photograph, `usability = 1 − clip(CER, 0, 1)`, the character error rate of
Tesseract on the page, scored by RMSE on the private Kaggle leaderboard of the competition
*Snap or Retake: Document Photo Usability*.

**The selected submission** finds the sheet of paper in the photograph with corner detectors of its
own and, where they can still be seen, with the painted-out corner markers; warps the sheet to a flat
A4 page (the course's labelling pipeline did the same with those markers); turns the page the right
way up where a self-supervised check says it is upside down; and averages 107 networks: 92 fold
models of 23 experiments and 15 models of the same recipes trained on every photograph, half and
half. Twenty of the 23 experiments read the flattened sheet, each over four rectifications (three
detectors' and, where they are found, the markers'), so that no one rectification's error is every
network's; seven tenths of the weight is on the self-supervised vision transformers DINOv2 and
DINOv3. Its out-of-fold RMSE on the four `group_strict` folds is **0.0897** (the reference solution:
0.194); weighted to the test set's page sizes, which predicted the public scores, 0.0932. Its public
leaderboard score is **0.10300** (the reference: 0.216). The recipe is
[`configs/blend24.yaml`](configs/blend24.yaml). The second submission selected for the private
leaderboard is the same ensemble without the markers' sheet and without the turning,
[`configs/blend22.yaml`](configs/blend22.yaml) (out of fold 0.0904, public 0.10225, 5th place on
2026-12-10): the public pages did not confirm those two last steps, so the pair covers both answers.
The chain of validated changes that leads to them is in [`EXPERIMENTS.md`](EXPERIMENTS.md), and every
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
| 82 | the other sheet networks over the third as well (level out of fold, 0.0004 lower on the honest fold 0, below) | 0.0904 |
| 83 | where the painted-out corner markers can be found, the sheet warped onto them as a fourth view (0.0008 lower on the honest fold 0) | 0.0901 |
| 84 | every view turned the right way up where a self-supervised check says the page is upside down | 0.0897 |

The other rows of the log are changes that did not help, members of the ensemble, and two
measurements. Among the changes that did not help: wider or more regularised small networks
(rows 2, 3, 5), stronger augmentation (rows 11 and 51: a window of the canvas, the page upside down,
perturbed corners: each took away something the label sees), more epochs, full weight or a second
round for the pseudo-labels, colour input and multi-scale TTA (rows 18–22), windows at the camera's
native resolution beside the global view (row 24), attention pooling, multi-level pooling and a
distribution head (rows 25, 35, 36), a first layer at twice the resolution (rows 26–27), training
weighted to the test set's sharpness (row 28), ImageNet-12k weights (row 30), metadata as side
outputs (row 31), weight averaging (row 33), cleaner corner labels and illumination flattening for
the sheet (rows 53–54, 56), the large SigLIP 2 ViT-L (row 61), and, on the last day, a lower
threshold for turning the page, a gate on the photographs whose detectors disagree, separate
treatment of the worst photographs, a DINOv2 trained on the markers' sheets, a larger weight for
the markers' sheet, SigLIP 2 with layer-wise learning-rate decay (rows 85–90; the best SigLIP 2
network alone, 0.0954, but it errs where the ensemble does), and an offset for the photographs of
16:9 and wider cameras (row 91). Row 92 is the last day's review of the test-side chain (the
detectors do not memorise their training photographs; a quarter of the markers' frames are the wrong
ones; nothing is left for a student trained on the test photographs), row 93 a larger input for the
large sheets (better out of fold, not on the public pages). The last row, 94, restates the selected
submission. The measurements: the learning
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

**Several detectors, and an honest yardstick for them** (rows 77 and 80–82). When every network reads
the sheet of one detector, the ensemble cannot average away that detector's errors; averaging each
network over the sheets of two or three detectors can. Measuring it takes care: the detectors were
trained on every training photograph, so on the folds they rectify the validation photographs better
than they will any test photograph. On fold 0, DINOv2 with layer decay scores 0.1001 on the sheet of
the detector that saw those photographs and 0.1049 on the sheet of one trained without them.
Detectors trained without fold 0 give fold 0 the view the test set gets (`scripts/honest_views.py`):
there a third detector, the same heatmap network at 640 px instead of 384, lowered the nine DINO
fold members' blend by 0.0016 (90 % interval 0.0005 to 0.0030), although it finds the corners no
better on average; the same third sheet for the other sheet networks lowered the whole fold blend
there by a further 0.0004 (0.0001 to 0.0006). The ordinary out-of-fold score barely moved (0.0907 to
0.0904); the public score went from 0.1027 to 0.1024 and 0.10225, and the second detector had taken
it from 0.1043 to 0.1027.

**The markers' sheet, and the right way up** (rows 83–84). The paint over the ArUco markers carries
no sensor noise, so in a map of the photograph's local noise each marker is a quiet square.
[`src/markers.py`](src/markers.py) looks for the four of them near where the markers sit on a
detector's sheet, fits a square to the quietest box, and, where all four are clear (four photographs
in five), warps the photograph onto them: the label's own rectification, found without training
anything. As a fourth view it lowered the honest fold 0 by 0.0008 (0.0972 to 0.0964). Rectification
then makes the page's long side vertical but leaves open which end is up; the networks score an
upside-down sheet lower than the same sheet upright, and the test holds more of them than the
training set (12 % of its sheets against 5 %). [`src/orient.py`](src/orient.py) learns which way up
print is without OCR, as an ImageNet ResNet-18 that tells a training sheet from the same sheet turned
by 180 degrees, and every view is turned where it says p > 0.8: the 101 training photographs it turns
went from 0.0979 to 0.0901, the whole fold blend from 0.0901 to 0.0897. The public pages moved the
other way (0.10225, 0.10237 and 0.10300 for steps 82, 83 and 84), within the noise of the seventy or
so public photographs that the turning changes, which come from a handful of recordings; hence the
second selected submission.

**A larger input for the large sheets** (row 93, not selected). The label was computed on the page
at the camera's full resolution, and a network trained at 1024 px sees a sheet that is 1700 px long
in the photograph at 920. A vision transformer takes any input size (its position embeddings are
interpolated), so a DINO member can predict a large sheet, one at least 1300 px long in the
photograph ([`src/sheet.py`](src/sheet.py), `sheet_long_px`: five training photographs in six, two
test photographs in three), once more on its own view at a slightly larger input than it was trained
at, 896 px for 768 and 1152 px for 1024, with half of its weight there (`src/predict.py --large`); no
network is retrained. With the same weights at 1152 px instead of 1024 px, DINOv2 with layer decay
goes from 0.0929 to 0.0913 out of fold: the large sheets gain (0.0912 to 0.0889), the small ones lose
(0.1016 to 0.1033), hence the gate; at 1280 px the page looks too large to the network and the score
falls back (0.0945). A network trained at 768 px gains the same on the large sheets at 864 and at
896 px; SigLIP 2 loses at any larger input. With eight DINO members predicted this way
([`configs/blend25.yaml`](configs/blend25.yaml)) the fold blend goes from 0.0904 to 0.0900, better
on all four folds, but the public pages did not confirm it (0.10243 against 0.10225), the fourth
step in a row to score better out of fold and worse there (rows 83, 84, 89 and 93). The pair selected
for the private leaderboard therefore stays as it was.

**The ensemble** ([`configs/blend24.yaml`](configs/blend24.yaml), rows 71, 72 and 80–84: the members and weights of blend22). Each family has the same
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
1024 × 1448 A4 with a 5 % margin; where the noise map shows all four painted-out markers clearly, it is
also warped onto them; the orientation check turns each of those sheets by 180 degrees where it calls
the page upside down; each sheet network reads all of those sheets in grey at its own size (or, for
the three photograph members, the photograph letterboxed on an upright canvas), each also mirrored,
the mean of them all; then the fixed weights of the recipe. No OCR, no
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
.venv/bin/python -m src.markers rectify --prior data/work/sheet2 --splits test --work data/work/sheet20
                                          # the fourth: the painted-out markers' sheet, where all four are found
for v in sheet2 sheet sheet13 sheet20; do # every view the right way up: <view>u, turned sheets and links
  .venv/bin/python -m src.orient upright --weights models/sheet/orient.pt --work data/work/$v --out data/work/${v}u --splits test
done
```

The rectification needs the corner detectors, `models/sheet/heat.pt`, `sheet.pt` and `heat640.pt`, and
the turning needs the orientation check, `models/sheet/orient.pt`: from the releases (see
[The checkpoints](#the-checkpoints)) or trained anew (see [From scratch](#from-scratch)). The
markers' search trains nothing.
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

The release [`v2.0`](https://github.com/c9n6zk/snap-or-retake/releases/tag/v2.0) holds the 107
networks and the three corner detectors (111 assets, 28.4 GB); the release
[`v2.1`](https://github.com/c9n6zk/snap-or-retake/releases/tag/v2.1) adds the orientation check and
the members' validation files and test predictions of blend24 (see [The checkpoints](#the-checkpoints)).
[`scripts/fetch_checkpoints.sh`](scripts/fetch_checkpoints.sh) downloads a release into `models/`,
checks every file against `release/<tag>.sha256`, and unpacks the members' files into `models/` and
`submissions/`. Rectify the photographs with the three detectors and the markers, and turn the views
upright (the rectification lines of the setup above), then:

```bash
scripts/fetch_checkpoints.sh && TAG=v2.1 scripts/fetch_checkpoints.sh
.venv/bin/python scripts/final_blend.py configs/blend24.yaml --predict
.venv/bin/python scripts/check_submission.py submissions/blend24_all50_tta.csv
```

`--predict` first writes every member's test prediction anew (`src.predict` with its four fold
models, or its all-data model, on each of its four upright sheets and their mirror images), then
scores the fold blend out of fold (0.0897, test-weighted 0.0932) from the members' validation files in
`models/<x>_tta/` and `models/<x>_ttav5/`, and writes the three files of the recipe: the fold blend,
the all-data blend and their half-and-half mix, `submissions/blend24_all50_tta.csv`. Without
`--predict` the script mixes the released member predictions and rebuilds the uploaded file byte for
byte; predictions made anew on another GPU or in another precision differ by floating-point noise
(about 1e-3 per photograph; seven members redone on the Mac moved the blend by at most 0.0004). Three
of blend24's members were redone along exactly this path on the last day (the markers' sheet and the
four upright caches built anew, then `src.predict`: an EfficientNet-V2-S fold member and the DINOv2
all-data models at 768 and at 1024 px) and match their released files to 0.0004. The
second selected submission is `scripts/final_blend.py configs/blend22.yaml`, from the members' files
of `v2.0` (its three sheets need no markers and no turning).

### From scratch

1. **The corner detector.** `python scripts/sheet_labels.py` (the corners of 1292 training
   photographs of 49 pages, by registration, into `data/work/sheet/corners.csv`), then
   `python -m src.sheet train --kind heat --out models/sheet/heat.pt` (with `--holdout 0` it reports
   the corner error on a held-out fold instead), the corner regressor
   `python -m src.sheet train --kind regress --out models/sheet/sheet.pt` and the heatmap detector at
   640 px `python -m src.sheet train --size 640 --out models/sheet/heat640.pt`; the orientation check
   `python -m src.orient train --work data/work/sheet2 --out models/sheet/orient.pt` (for its
   validation, `--half 0` and `--half 1`: trained without the pages of one `layout_id` parity, each
   scoring the other). Then the rectification lines of the setup (the markers' search trains nothing).
2. **Each member of the recipe.** A fold member `<x>_tta` is `configs/<x>.yaml` trained on the four
   folds, its validation files with TTA, and its test prediction:
   ```bash
   scripts/folds.sh configs/<x>.yaml models/<x>          # the checks of scripts/sanity.py, folds 0-3, out-of-fold RMSE
   python scripts/tta_val.py models/<x> --tta hflip --out models/<x>_tta
   python -m src.predict models/<x>/*_fold?_*.pt --tta hflip --out submissions/<x>_tta.csv
   ```
   A member over two or three sheets, `<x>_ttav` or `<x>_ttav3`, adds them to both commands:
   `--views data/work/sheet` or `--views data/work/sheet data/work/sheet13`, and `--out` with its name;
   a member of blend24, `<x>_ttav5`, reads the upright caches: `--work data/work/sheet2u --views
   data/work/sheetu data/work/sheet13u data/work/sheet20u` (a photograph without markers is averaged
   over the three views that hold it).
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
3. **The blend.** `python scripts/final_blend.py configs/blend24.yaml` (and `configs/blend22.yaml`).

A run on another GPU differs from the logged numbers by the usual device and seed noise: about 0.002
of out-of-fold RMSE for a ConvNeXt, 0.003 for DINOv2, 0.0035 for ResNet-18.

## The checkpoints

The 107 networks of both selected submissions (`configs/blend24.yaml` and `configs/blend22.yaml`),
their three corner detectors (`models/sheet/heat.pt`, `sheet.pt`, `heat640.pt`) and
`blend22_members.tar.gz` are the 111 assets
of the GitHub release [`v2.0`](https://github.com/c9n6zk/snap-or-retake/releases/tag/v2.0) of this
repository, 28,417,854,338 bytes in all. An asset is named after its path under `models/` with `/` as
`__` (`models/sheet/heat.pt` is `sheet__heat.pt`) and downloads from
`https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/<asset>`;
[`scripts/fetch_checkpoints.sh`](scripts/fetch_checkpoints.sh) fetches them all into place and checks
them against [`release/v2.0.sha256`](release/v2.0.sha256). Each checkpoint holds its config, so
`src.predict` rebuilds the network and its input from the file alone. `blend22_members.tar.gz` holds
the four validation files of every fold member and the test prediction of every member, from which
`scripts/final_blend.py configs/blend22.yaml` scores the fold blend and rebuilds the uploaded
submission byte for byte. The same 107 networks make up blend18 (row 72), so the release covers it
too.

<details>
<summary>The 111 assets of <code>v2.0</code>: size in bytes and SHA-256</summary>

| asset | bytes | SHA-256 |
|---|---:|---|
| [`convnext_small_768_rect_pl__convnext_small_768_fold0_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/convnext_small_768_rect_pl__convnext_small_768_fold0_seed42.pt) | 197,952,287 | `b79760aeb5a61c4548ea13b6fba51e252a3f46a67b969454b6b81f6380befc56` |
| [`convnext_small_768_rect_pl__convnext_small_768_fold1_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/convnext_small_768_rect_pl__convnext_small_768_fold1_seed42.pt) | 197,952,287 | `069d0263ea15b145d604935a9129fee225c9df0ef0fef786e137cea16b023a9c` |
| [`convnext_small_768_rect_pl__convnext_small_768_fold2_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/convnext_small_768_rect_pl__convnext_small_768_fold2_seed42.pt) | 197,952,287 | `1b7a688ff22361eb4968fb3cce7af838082126fa833f9dd380d0345caadb40ae` |
| [`convnext_small_768_rect_pl__convnext_small_768_fold3_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/convnext_small_768_rect_pl__convnext_small_768_fold3_seed42.pt) | 197,952,287 | `2c7248b6abd5c833f12cfc40af16e46b47894f4b8928da0f9be77588feed3f35` |
| [`convnext_small_768_rect_pl_s7__convnext_small_768_fold0_seed7.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/convnext_small_768_rect_pl_s7__convnext_small_768_fold0_seed7.pt) | 197,951,937 | `9dc9f84aada508bac58880798860edbec0b83bd4bf33f265941d79570f3ddb70` |
| [`convnext_small_768_rect_pl_s7__convnext_small_768_fold1_seed7.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/convnext_small_768_rect_pl_s7__convnext_small_768_fold1_seed7.pt) | 197,951,937 | `24a6ee00e80df73742eb4c28ef0cef411332fdcfb36540ae9aed058e65d87abd` |
| [`convnext_small_768_rect_pl_s7__convnext_small_768_fold2_seed7.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/convnext_small_768_rect_pl_s7__convnext_small_768_fold2_seed7.pt) | 197,951,937 | `f55cc14073b46224747b473048b0ad64b202614eeb882adf8076c73661be0115` |
| [`convnext_small_768_rect_pl_s7__convnext_small_768_fold3_seed7.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/convnext_small_768_rect_pl_s7__convnext_small_768_fold3_seed7.pt) | 197,951,937 | `272dd2b8e30f7e3a489f621a5b51aa402c05888fe30fbfc4e8fae87fe4dd0f77` |
| [`convnext_small_768_rect_pl_s11__convnext_small_768_fold0_seed11.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/convnext_small_768_rect_pl_s11__convnext_small_768_fold0_seed11.pt) | 197,952,287 | `7b3e0b200992d1d914ce9e0a0ef7daeff22cb12ef48943955ad382874eb82be0` |
| [`convnext_small_768_rect_pl_s11__convnext_small_768_fold1_seed11.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/convnext_small_768_rect_pl_s11__convnext_small_768_fold1_seed11.pt) | 197,952,287 | `25ba9a529dcac03728a18006044fd0757294db8bc369402a25b6c57b46838e41` |
| [`convnext_small_768_rect_pl_s11__convnext_small_768_fold2_seed11.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/convnext_small_768_rect_pl_s11__convnext_small_768_fold2_seed11.pt) | 197,952,287 | `c277857bc22a19f9650c22371d7ac751fbfa4b4048ef58062019d58820461be1` |
| [`convnext_small_768_rect_pl_s11__convnext_small_768_fold3_seed11.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/convnext_small_768_rect_pl_s11__convnext_small_768_fold3_seed11.pt) | 197,952,287 | `7d33b11136cab9a3360937d02dd2c2ab57ddc184a2894272b646ddc9f081e774` |
| [`convnext_small_768_sheet2__convnext_small_768_fold0_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/convnext_small_768_sheet2__convnext_small_768_fold0_seed42.pt) | 197,952,287 | `71e5665217ccfa99938a6bf0d756653b81737eee07c7d30f18f2d27673a9eadc` |
| [`convnext_small_768_sheet2__convnext_small_768_fold1_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/convnext_small_768_sheet2__convnext_small_768_fold1_seed42.pt) | 197,952,287 | `c8e22e0bbde04ceb4b9897ff4e64f1c897b8bd9692e862e061986374a05bf84c` |
| [`convnext_small_768_sheet2__convnext_small_768_fold2_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/convnext_small_768_sheet2__convnext_small_768_fold2_seed42.pt) | 197,952,287 | `c18caa3cd30d6f2cc8333e4640fb9ec548e552a64256c64358707c6f94c9d361` |
| [`convnext_small_768_sheet2__convnext_small_768_fold3_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/convnext_small_768_sheet2__convnext_small_768_fold3_seed42.pt) | 197,952,287 | `5499f7c01a95b8cd4bc91aadef75b045034d90c5b824bd6032676fee3b5182f0` |
| [`convnext_small_768_sheet2_s7__convnext_small_768_fold0_seed7.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/convnext_small_768_sheet2_s7__convnext_small_768_fold0_seed7.pt) | 197,951,937 | `71ebefce9d4f06b43b8b64f798a851214200eb4213fdc0263bc429233dc510be` |
| [`convnext_small_768_sheet2_s7__convnext_small_768_fold1_seed7.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/convnext_small_768_sheet2_s7__convnext_small_768_fold1_seed7.pt) | 197,951,937 | `f3f9ef3f7709fc76f7839695a41e141583959d7b2357d5fed1b7b1be752ae503` |
| [`convnext_small_768_sheet2_s7__convnext_small_768_fold2_seed7.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/convnext_small_768_sheet2_s7__convnext_small_768_fold2_seed7.pt) | 197,951,937 | `b5a4e1f8ab514603088d35dbb622622f92ee11909ded1b44a51a4862709a559d` |
| [`convnext_small_768_sheet2_s7__convnext_small_768_fold3_seed7.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/convnext_small_768_sheet2_s7__convnext_small_768_fold3_seed7.pt) | 197,951,937 | `647eac2fcb019d1579a3fe326d1046ec96d98a2d51b1b39aa7c90919c27973b5` |
| [`convnext_small_768_sheet2_bce__convnext_small_768_fold0_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/convnext_small_768_sheet2_bce__convnext_small_768_fold0_seed42.pt) | 197,952,287 | `9eb19d26c81d494db49344ce924085d82f395d1e05e4596dddc303fdd93d648b` |
| [`convnext_small_768_sheet2_bce__convnext_small_768_fold1_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/convnext_small_768_sheet2_bce__convnext_small_768_fold1_seed42.pt) | 197,952,287 | `312d3fa6af34f64c8d194085c917a1009654aec97dfb2a89e76d92b5fcea2880` |
| [`convnext_small_768_sheet2_bce__convnext_small_768_fold2_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/convnext_small_768_sheet2_bce__convnext_small_768_fold2_seed42.pt) | 197,952,287 | `02332a5624bc3e55083424f0e2dd2dea9fa6623af4ed4d27751cba4bd44f2c5f` |
| [`convnext_small_768_sheet2_bce__convnext_small_768_fold3_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/convnext_small_768_sheet2_bce__convnext_small_768_fold3_seed42.pt) | 197,952,287 | `64342612c785f94727f6a7ecd89240c56aa456c35fc920962424595f89f2ea0d` |
| [`convnext_small_768_sheet2_bce_s7__convnext_small_768_fold0_seed7.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/convnext_small_768_sheet2_bce_s7__convnext_small_768_fold0_seed7.pt) | 197,951,937 | `56161918623fe9b955559d737d64f08c55b89b56857982d925b0a9b960c67977` |
| [`convnext_small_768_sheet2_bce_s7__convnext_small_768_fold1_seed7.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/convnext_small_768_sheet2_bce_s7__convnext_small_768_fold1_seed7.pt) | 197,951,937 | `d7c169d2816998b6e5e8d22f6e1423a38faa7c4d15923fcbcb30dc9ee5cd091c` |
| [`convnext_small_768_sheet2_bce_s7__convnext_small_768_fold2_seed7.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/convnext_small_768_sheet2_bce_s7__convnext_small_768_fold2_seed7.pt) | 197,951,937 | `27f97de26d3665aafaab310a786ee76a839907d67bb2f55ecd5003e690c944ec` |
| [`convnext_small_768_sheet2_bce_s7__convnext_small_768_fold3_seed7.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/convnext_small_768_sheet2_bce_s7__convnext_small_768_fold3_seed7.pt) | 197,951,937 | `51e2dc491a283b4fb68f7ca1bb861e0d07572f5c2258e825ef840283a6c28566` |
| [`efficientnet_v2_s_768_sheet2__efficientnet_v2_s_768_fold0_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/efficientnet_v2_s_768_sheet2__efficientnet_v2_s_768_fold0_seed42.pt) | 81,626,417 | `794ebcc154ccdfbd07a528654522981d5cfbf458aa0002d5636e61cc2e24fd37` |
| [`efficientnet_v2_s_768_sheet2__efficientnet_v2_s_768_fold1_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/efficientnet_v2_s_768_sheet2__efficientnet_v2_s_768_fold1_seed42.pt) | 81,626,417 | `d274e3195a8598d2acf5025fc9659cf348e1288564fc6bc5201a3e793110939e` |
| [`efficientnet_v2_s_768_sheet2__efficientnet_v2_s_768_fold2_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/efficientnet_v2_s_768_sheet2__efficientnet_v2_s_768_fold2_seed42.pt) | 81,626,417 | `849773b43b81a70c25f28fe712e02c030cfc83e30cfc0febf905f60ea1de98ef` |
| [`efficientnet_v2_s_768_sheet2__efficientnet_v2_s_768_fold3_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/efficientnet_v2_s_768_sheet2__efficientnet_v2_s_768_fold3_seed42.pt) | 81,626,417 | `1a12e1a26116cd89b364055a3a3055a44b9580b79c37eca8622776da890d3bf4` |
| [`efficientnet_v2_s_768_sheet2_s7__efficientnet_v2_s_768_fold0_seed7.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/efficientnet_v2_s_768_sheet2_s7__efficientnet_v2_s_768_fold0_seed7.pt) | 81,625,627 | `7291b1a0b9f6ab4563439e2a77cecbaede535c0ef4713fb11e0350ba7e38fe1c` |
| [`efficientnet_v2_s_768_sheet2_s7__efficientnet_v2_s_768_fold1_seed7.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/efficientnet_v2_s_768_sheet2_s7__efficientnet_v2_s_768_fold1_seed7.pt) | 81,625,627 | `4609769e634d2579dce6951d84f3b9959b5960f79696ae34ce184bba0d1f8b94` |
| [`efficientnet_v2_s_768_sheet2_s7__efficientnet_v2_s_768_fold2_seed7.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/efficientnet_v2_s_768_sheet2_s7__efficientnet_v2_s_768_fold2_seed7.pt) | 81,625,627 | `df8a6e9f0fd97f14d7d190bf087853881b0c26ef341931e2eec33720d04080c8` |
| [`efficientnet_v2_s_768_sheet2_s7__efficientnet_v2_s_768_fold3_seed7.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/efficientnet_v2_s_768_sheet2_s7__efficientnet_v2_s_768_fold3_seed7.pt) | 81,625,627 | `81e4b5d6e6a5f36bd79caa6a0bbb5ad0f162bf9dc955b7e060e17f7769129be6` |
| [`efficientnet_v2_s_1024_sheet2__efficientnet_v2_s_1024_fold0_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/efficientnet_v2_s_1024_sheet2__efficientnet_v2_s_1024_fold0_seed42.pt) | 81,627,207 | `0861069c317c6b758a9acfd87d735709ae986204df6cb9449d536063089472c6` |
| [`efficientnet_v2_s_1024_sheet2__efficientnet_v2_s_1024_fold1_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/efficientnet_v2_s_1024_sheet2__efficientnet_v2_s_1024_fold1_seed42.pt) | 81,627,207 | `b5e405a0fadc410bfadca6b7f0093484a32059d7e3f83d648b4a49ff29287391` |
| [`efficientnet_v2_s_1024_sheet2__efficientnet_v2_s_1024_fold2_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/efficientnet_v2_s_1024_sheet2__efficientnet_v2_s_1024_fold2_seed42.pt) | 81,627,207 | `10cdaca9020897ed0c8d83147d96d38cd1bc99c9d6ab1b2f2a6c50c488a26511` |
| [`efficientnet_v2_s_1024_sheet2__efficientnet_v2_s_1024_fold3_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/efficientnet_v2_s_1024_sheet2__efficientnet_v2_s_1024_fold3_seed42.pt) | 81,627,207 | `3beb0799e029f5c8056872daa1fb95b008b2c054e96ebef42278474a6a43a244` |
| [`siglip2_b16_768_sheet2_bce__timm_vit_base_patch16_siglip_gap_512.v2_webli_768_fold0_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/siglip2_b16_768_sheet2_bce__timm_vit_base_patch16_siglip_gap_512.v2_webli_768_fold0_seed42.pt) | 345,810,038 | `0a7e236ace9ca06884c7aad3e750306c92bf5b3f24ab3d2ed959d8dee0223794` |
| [`siglip2_b16_768_sheet2_bce__timm_vit_base_patch16_siglip_gap_512.v2_webli_768_fold1_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/siglip2_b16_768_sheet2_bce__timm_vit_base_patch16_siglip_gap_512.v2_webli_768_fold1_seed42.pt) | 345,810,038 | `40b19c74426e03bfc3a6e708ec544979cae2dc412eac970d5241a0f1bd94193d` |
| [`siglip2_b16_768_sheet2_bce__timm_vit_base_patch16_siglip_gap_512.v2_webli_768_fold2_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/siglip2_b16_768_sheet2_bce__timm_vit_base_patch16_siglip_gap_512.v2_webli_768_fold2_seed42.pt) | 345,810,038 | `3e65cfadea667084cb95fb30574b84d9202b18d53b8ceb8a7d0df9d4d371fc17` |
| [`siglip2_b16_768_sheet2_bce__timm_vit_base_patch16_siglip_gap_512.v2_webli_768_fold3_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/siglip2_b16_768_sheet2_bce__timm_vit_base_patch16_siglip_gap_512.v2_webli_768_fold3_seed42.pt) | 345,810,038 | `0e4687711f45bae540116631e641de339166236ad8960eb0da0a8ce3cd7c1d4d` |
| [`siglip2_b16_768_sheet2_bce_s11__timm_vit_base_patch16_siglip_gap_512.v2_webli_768_fold0_seed11.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/siglip2_b16_768_sheet2_bce_s11__timm_vit_base_patch16_siglip_gap_512.v2_webli_768_fold0_seed11.pt) | 345,812,150 | `8dd209c99b095cad80ba3567289869b160d5e8d09ddd959a12ae71477044a19c` |
| [`siglip2_b16_768_sheet2_bce_s11__timm_vit_base_patch16_siglip_gap_512.v2_webli_768_fold1_seed11.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/siglip2_b16_768_sheet2_bce_s11__timm_vit_base_patch16_siglip_gap_512.v2_webli_768_fold1_seed11.pt) | 345,812,150 | `26984ac79974a02281a302c46b710cfccbf46dae98a16bfe622c46488270977b` |
| [`siglip2_b16_768_sheet2_bce_s11__timm_vit_base_patch16_siglip_gap_512.v2_webli_768_fold2_seed11.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/siglip2_b16_768_sheet2_bce_s11__timm_vit_base_patch16_siglip_gap_512.v2_webli_768_fold2_seed11.pt) | 345,812,150 | `250c332bbf9b915f5ba234269a9802acbd611029930b9077954869631443cd77` |
| [`siglip2_b16_768_sheet2_bce_s11__timm_vit_base_patch16_siglip_gap_512.v2_webli_768_fold3_seed11.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/siglip2_b16_768_sheet2_bce_s11__timm_vit_base_patch16_siglip_gap_512.v2_webli_768_fold3_seed11.pt) | 345,812,150 | `e87f7d5eabb9ae8ae0b1bc8f789773ff16180ecdd123fa356acb8bb5b0b77b0c` |
| [`siglip2_b16_768_sheet2_bce_s7__timm_vit_base_patch16_siglip_gap_512.v2_webli_768_fold0_seed7.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/siglip2_b16_768_sheet2_bce_s7__timm_vit_base_patch16_siglip_gap_512.v2_webli_768_fold0_seed7.pt) | 345,811,991 | `931ed34e264c6f42cff2c136598da9f4f4fbed813360955547b091f8aaa5d392` |
| [`siglip2_b16_768_sheet2_bce_s7__timm_vit_base_patch16_siglip_gap_512.v2_webli_768_fold1_seed7.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/siglip2_b16_768_sheet2_bce_s7__timm_vit_base_patch16_siglip_gap_512.v2_webli_768_fold1_seed7.pt) | 345,811,991 | `9c003129551d055df8d4a8b75ff1c56ef440be698ecd33f1880b9a8d38d7955b` |
| [`siglip2_b16_768_sheet2_bce_s7__timm_vit_base_patch16_siglip_gap_512.v2_webli_768_fold2_seed7.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/siglip2_b16_768_sheet2_bce_s7__timm_vit_base_patch16_siglip_gap_512.v2_webli_768_fold2_seed7.pt) | 345,809,879 | `6fed558e20e3a80536b5ddb973d9f096f1b72eb50baad5d1b6efc047d5ac273f` |
| [`siglip2_b16_768_sheet2_bce_s7__timm_vit_base_patch16_siglip_gap_512.v2_webli_768_fold3_seed7.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/siglip2_b16_768_sheet2_bce_s7__timm_vit_base_patch16_siglip_gap_512.v2_webli_768_fold3_seed7.pt) | 345,809,879 | `f901adfc7525a8632db5a61fcf9c030739242581ee7656d8eb5f404fc1a72a7f` |
| [`siglip2_b16_1024_sheet2_bce__timm_vit_base_patch16_siglip_gap_512.v2_webli_1024_fold0_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/siglip2_b16_1024_sheet2_bce__timm_vit_base_patch16_siglip_gap_512.v2_webli_1024_fold0_seed42.pt) | 345,811,736 | `58d39aa1d1b465780c8833fd43815ff664514aeaf661cf727c63d2de9a4961e0` |
| [`siglip2_b16_1024_sheet2_bce__timm_vit_base_patch16_siglip_gap_512.v2_webli_1024_fold1_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/siglip2_b16_1024_sheet2_bce__timm_vit_base_patch16_siglip_gap_512.v2_webli_1024_fold1_seed42.pt) | 345,811,736 | `b6d31927c1f61152dce76f1ee073de3a1b5a787ffed6a82a92e15f3e2431efc6` |
| [`siglip2_b16_1024_sheet2_bce__timm_vit_base_patch16_siglip_gap_512.v2_webli_1024_fold2_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/siglip2_b16_1024_sheet2_bce__timm_vit_base_patch16_siglip_gap_512.v2_webli_1024_fold2_seed42.pt) | 345,811,736 | `a528af4851dc88a2319f5ead39035d2a696d4b913006073b71291cd9934b7b3e` |
| [`siglip2_b16_1024_sheet2_bce__timm_vit_base_patch16_siglip_gap_512.v2_webli_1024_fold3_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/siglip2_b16_1024_sheet2_bce__timm_vit_base_patch16_siglip_gap_512.v2_webli_1024_fold3_seed42.pt) | 345,811,736 | `caadf59faca468bc2000dca7e314bef6178fa4db4196bb87c454030e2e7cdb3b` |
| [`dinov2_b14_768_sheet2_bce__timm_vit_base_patch14_reg4_dinov2.lvd142m_768_fold0_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/dinov2_b14_768_sheet2_bce__timm_vit_base_patch14_reg4_dinov2.lvd142m_768_fold0_seed42.pt) | 346,416,321 | `3182f9b7785917cf3a24dc0d372ac0f561b8beb16a88b6b9d7bd86273ab5ba19` |
| [`dinov2_b14_768_sheet2_bce__timm_vit_base_patch14_reg4_dinov2.lvd142m_768_fold1_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/dinov2_b14_768_sheet2_bce__timm_vit_base_patch14_reg4_dinov2.lvd142m_768_fold1_seed42.pt) | 346,416,321 | `083133124df525c915ac6382df07f4869130b46c98136f90a14f416d3833e6aa` |
| [`dinov2_b14_768_sheet2_bce__timm_vit_base_patch14_reg4_dinov2.lvd142m_768_fold2_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/dinov2_b14_768_sheet2_bce__timm_vit_base_patch14_reg4_dinov2.lvd142m_768_fold2_seed42.pt) | 346,416,321 | `0184caf6c4b2dfed9e119e1bd549fec31e5482424f67bce3e3fbf63f2002e51c` |
| [`dinov2_b14_768_sheet2_bce__timm_vit_base_patch14_reg4_dinov2.lvd142m_768_fold3_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/dinov2_b14_768_sheet2_bce__timm_vit_base_patch14_reg4_dinov2.lvd142m_768_fold3_seed42.pt) | 346,416,321 | `d16d031b5ee5b67283cb4f27ac382dc67c6e475f1b83742482f2cafa5ea49388` |
| [`dinov2_b14_768_sheet2_bce_s7__timm_vit_base_patch14_reg4_dinov2.lvd142m_768_fold0_seed7.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/dinov2_b14_768_sheet2_bce_s7__timm_vit_base_patch14_reg4_dinov2.lvd142m_768_fold0_seed7.pt) | 346,416,138 | `1cd91cd7de8fd25003bab9fbc503328f44827ecc33ec5ea3eac25288f456a2c0` |
| [`dinov2_b14_768_sheet2_bce_s7__timm_vit_base_patch14_reg4_dinov2.lvd142m_768_fold1_seed7.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/dinov2_b14_768_sheet2_bce_s7__timm_vit_base_patch14_reg4_dinov2.lvd142m_768_fold1_seed7.pt) | 346,416,138 | `98a81343c2ea354378e0471c1cb6b53a93349001dfd2f5e0b88512acf597ec16` |
| [`dinov2_b14_768_sheet2_bce_s7__timm_vit_base_patch14_reg4_dinov2.lvd142m_768_fold2_seed7.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/dinov2_b14_768_sheet2_bce_s7__timm_vit_base_patch14_reg4_dinov2.lvd142m_768_fold2_seed7.pt) | 346,416,138 | `90aa9104e7fd7927ecb8c1dbebae391c268779d657dcebefecf93689ad7747c9` |
| [`dinov2_b14_768_sheet2_bce_s7__timm_vit_base_patch14_reg4_dinov2.lvd142m_768_fold3_seed7.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/dinov2_b14_768_sheet2_bce_s7__timm_vit_base_patch14_reg4_dinov2.lvd142m_768_fold3_seed7.pt) | 346,416,138 | `5bb0b41bfe1bd793074e6656540e4b074232f9dacacf800100b6fcc52442c03c` |
| [`dinov2_b14_768_sheet2_bce_ld75__timm_vit_base_patch14_reg4_dinov2.lvd142m_768_fold0_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/dinov2_b14_768_sheet2_bce_ld75__timm_vit_base_patch14_reg4_dinov2.lvd142m_768_fold0_seed42.pt) | 346,416,321 | `afe99db641f79656ace910038b48b3baee8d4358bd3235ae2fbaf668c484db21` |
| [`dinov2_b14_768_sheet2_bce_ld75__timm_vit_base_patch14_reg4_dinov2.lvd142m_768_fold1_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/dinov2_b14_768_sheet2_bce_ld75__timm_vit_base_patch14_reg4_dinov2.lvd142m_768_fold1_seed42.pt) | 346,416,321 | `84e183997263d7b2e6fe64e016fffdea4a56a9da28b86230108d654f7e12c1f2` |
| [`dinov2_b14_768_sheet2_bce_ld75__timm_vit_base_patch14_reg4_dinov2.lvd142m_768_fold2_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/dinov2_b14_768_sheet2_bce_ld75__timm_vit_base_patch14_reg4_dinov2.lvd142m_768_fold2_seed42.pt) | 346,416,321 | `564454c058bac4c46f38a54fd8abdfc4fbd3179ec0e25320582f39c1f3a46545` |
| [`dinov2_b14_768_sheet2_bce_ld75__timm_vit_base_patch14_reg4_dinov2.lvd142m_768_fold3_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/dinov2_b14_768_sheet2_bce_ld75__timm_vit_base_patch14_reg4_dinov2.lvd142m_768_fold3_seed42.pt) | 346,416,321 | `e41129c0b717d3cfe4022668037b9f48b325b9b6a742268cb6cd989a916ff582` |
| [`dinov2_b14_768_sheet2_bce_ld75_s7__timm_vit_base_patch14_reg4_dinov2.lvd142m_768_fold0_seed7.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/dinov2_b14_768_sheet2_bce_ld75_s7__timm_vit_base_patch14_reg4_dinov2.lvd142m_768_fold0_seed7.pt) | 346,416,635 | `b612a8e8a58a7df644b14ac587af75fd0b2cad1ae732e3eb4f819c18a4723aeb` |
| [`dinov2_b14_768_sheet2_bce_ld75_s7__timm_vit_base_patch14_reg4_dinov2.lvd142m_768_fold1_seed7.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/dinov2_b14_768_sheet2_bce_ld75_s7__timm_vit_base_patch14_reg4_dinov2.lvd142m_768_fold1_seed7.pt) | 346,416,635 | `ca6244a766d4c28057453bf31c1ef4ba78b3f6b28acd264859e9dae712b871c6` |
| [`dinov2_b14_768_sheet2_bce_ld75_s7__timm_vit_base_patch14_reg4_dinov2.lvd142m_768_fold2_seed7.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/dinov2_b14_768_sheet2_bce_ld75_s7__timm_vit_base_patch14_reg4_dinov2.lvd142m_768_fold2_seed7.pt) | 346,416,635 | `c6460e90e5baa987d98f7fe0ea10d948978e4b3beec439e0f6c7a86e39cf866f` |
| [`dinov2_b14_768_sheet2_bce_ld75_s7__timm_vit_base_patch14_reg4_dinov2.lvd142m_768_fold3_seed7.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/dinov2_b14_768_sheet2_bce_ld75_s7__timm_vit_base_patch14_reg4_dinov2.lvd142m_768_fold3_seed7.pt) | 346,416,635 | `17d813f3886dec408e105b990e7e2949ea018875724cba62b84467a7c7301afd` |
| [`dinov2_b14_1024_sheet2_bce__timm_vit_base_patch14_reg4_dinov2.lvd142m_1024_fold0_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/dinov2_b14_1024_sheet2_bce__timm_vit_base_patch14_reg4_dinov2.lvd142m_1024_fold0_seed42.pt) | 346,416,568 | `21be229168f96c0c686ba0ebbbd9b43fdc2443a0c1225db17f5fae4cbef966d8` |
| [`dinov2_b14_1024_sheet2_bce__timm_vit_base_patch14_reg4_dinov2.lvd142m_1024_fold1_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/dinov2_b14_1024_sheet2_bce__timm_vit_base_patch14_reg4_dinov2.lvd142m_1024_fold1_seed42.pt) | 346,416,568 | `545603febbdc3f8a0a42572dbabd2cae0a11c8a89a92ed5d320c681439d75e8f` |
| [`dinov2_b14_1024_sheet2_bce__timm_vit_base_patch14_reg4_dinov2.lvd142m_1024_fold2_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/dinov2_b14_1024_sheet2_bce__timm_vit_base_patch14_reg4_dinov2.lvd142m_1024_fold2_seed42.pt) | 346,416,568 | `2c2318fe5ad066161c063a00a604da59c670ca5b5a097abdf3a8769c395e6799` |
| [`dinov2_b14_1024_sheet2_bce__timm_vit_base_patch14_reg4_dinov2.lvd142m_1024_fold3_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/dinov2_b14_1024_sheet2_bce__timm_vit_base_patch14_reg4_dinov2.lvd142m_1024_fold3_seed42.pt) | 346,416,568 | `0495a21798a19742c071502d17d43f3bf5907ab5e0ec13c671e85fd8d26cac6a` |
| [`dinov2_b14_1024_sheet2_bce_ld75__timm_vit_base_patch14_reg4_dinov2.lvd142m_1024_fold0_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/dinov2_b14_1024_sheet2_bce_ld75__timm_vit_base_patch14_reg4_dinov2.lvd142m_1024_fold0_seed42.pt) | 346,416,568 | `e94101f6f2de32a987a15c4f391f5f34940c9e3a932319fed9eadc715620c14d` |
| [`dinov2_b14_1024_sheet2_bce_ld75__timm_vit_base_patch14_reg4_dinov2.lvd142m_1024_fold1_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/dinov2_b14_1024_sheet2_bce_ld75__timm_vit_base_patch14_reg4_dinov2.lvd142m_1024_fold1_seed42.pt) | 346,416,568 | `0a74c4db4fbad19061ca5bff5b6058d32b1830aaa60b765b88d0f206bfdf4b3d` |
| [`dinov2_b14_1024_sheet2_bce_ld75__timm_vit_base_patch14_reg4_dinov2.lvd142m_1024_fold2_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/dinov2_b14_1024_sheet2_bce_ld75__timm_vit_base_patch14_reg4_dinov2.lvd142m_1024_fold2_seed42.pt) | 346,416,568 | `1808dcac31eb859a5a08f4937dd5bf3b92b9f992e1aec3cfd54ded180e7b6f76` |
| [`dinov2_b14_1024_sheet2_bce_ld75__timm_vit_base_patch14_reg4_dinov2.lvd142m_1024_fold3_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/dinov2_b14_1024_sheet2_bce_ld75__timm_vit_base_patch14_reg4_dinov2.lvd142m_1024_fold3_seed42.pt) | 346,416,568 | `83f5cbcb8cdab77418dd13643a52dd68335dee6a16c65a9d3e4ad90823a46ccd` |
| [`dinov3_b16_768_sheet2_bce__timm_vit_base_patch16_dinov3.lvd1689m_768_fold0_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/dinov3_b16_768_sheet2_bce__timm_vit_base_patch16_dinov3.lvd1689m_768_fold0_seed42.pt) | 342,646,428 | `635aabcd32c85732228f85e0554f402f3906805e6abdf3536ccdec44078ff168` |
| [`dinov3_b16_768_sheet2_bce__timm_vit_base_patch16_dinov3.lvd1689m_768_fold1_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/dinov3_b16_768_sheet2_bce__timm_vit_base_patch16_dinov3.lvd1689m_768_fold1_seed42.pt) | 342,646,428 | `18e87987250f71e139676c11866c4e1e4952fb1d5c504db9f5b8f5f834001714` |
| [`dinov3_b16_768_sheet2_bce__timm_vit_base_patch16_dinov3.lvd1689m_768_fold2_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/dinov3_b16_768_sheet2_bce__timm_vit_base_patch16_dinov3.lvd1689m_768_fold2_seed42.pt) | 342,646,428 | `28562a05d927e8a5935e17e04e166ec499ca7d744825c44b8c5d9d8fa7138dc7` |
| [`dinov3_b16_768_sheet2_bce__timm_vit_base_patch16_dinov3.lvd1689m_768_fold3_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/dinov3_b16_768_sheet2_bce__timm_vit_base_patch16_dinov3.lvd1689m_768_fold3_seed42.pt) | 342,646,428 | `0daecc254a1ee938136f0e3a9729f51ab64514eebf3d5436be421d21f4f24e84` |
| [`dinov3_b16_768_sheet2_bce_ld75__timm_vit_base_patch16_dinov3.lvd1689m_768_fold0_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/dinov3_b16_768_sheet2_bce_ld75__timm_vit_base_patch16_dinov3.lvd1689m_768_fold0_seed42.pt) | 342,646,492 | `5441c92c1bbe0720b3a694822a282117998962ff4b87e591f9fe5d430a0f76f1` |
| [`dinov3_b16_768_sheet2_bce_ld75__timm_vit_base_patch16_dinov3.lvd1689m_768_fold1_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/dinov3_b16_768_sheet2_bce_ld75__timm_vit_base_patch16_dinov3.lvd1689m_768_fold1_seed42.pt) | 342,646,492 | `47c6155e2ff3dca89d310f37fbafdc5e5decfa7b6bbf69f283fde883cdac133e` |
| [`dinov3_b16_768_sheet2_bce_ld75__timm_vit_base_patch16_dinov3.lvd1689m_768_fold2_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/dinov3_b16_768_sheet2_bce_ld75__timm_vit_base_patch16_dinov3.lvd1689m_768_fold2_seed42.pt) | 342,646,492 | `dc2deee98ab99b40eeea830c745eb1bcf49d7f7efbfd1d691be61b4a5b98ea28` |
| [`dinov3_b16_768_sheet2_bce_ld75__timm_vit_base_patch16_dinov3.lvd1689m_768_fold3_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/dinov3_b16_768_sheet2_bce_ld75__timm_vit_base_patch16_dinov3.lvd1689m_768_fold3_seed42.pt) | 342,646,492 | `5b1feee47def75406846f935bdff9276b2708a8c1d8cb88ca146720f6582c1ed` |
| [`dinov3_b16_1024_sheet2_bce__timm_vit_base_patch16_dinov3.lvd1689m_1024_fold0_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/dinov3_b16_1024_sheet2_bce__timm_vit_base_patch16_dinov3.lvd1689m_1024_fold0_seed42.pt) | 342,646,598 | `b1526667bc468090ada92e3c67629576a94aa29a15d68a03f3fb5b6e550bf60c` |
| [`dinov3_b16_1024_sheet2_bce__timm_vit_base_patch16_dinov3.lvd1689m_1024_fold1_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/dinov3_b16_1024_sheet2_bce__timm_vit_base_patch16_dinov3.lvd1689m_1024_fold1_seed42.pt) | 342,646,598 | `8c5a71a9be338857ea7acb47ff47eb2d07c20393526cdc5a8b3679a8a52559cf` |
| [`dinov3_b16_1024_sheet2_bce__timm_vit_base_patch16_dinov3.lvd1689m_1024_fold2_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/dinov3_b16_1024_sheet2_bce__timm_vit_base_patch16_dinov3.lvd1689m_1024_fold2_seed42.pt) | 342,646,598 | `525bb4a2a1edd0ef294cbca751450253245d146deeb662d2cf09de2f378d346e` |
| [`dinov3_b16_1024_sheet2_bce__timm_vit_base_patch16_dinov3.lvd1689m_1024_fold3_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/dinov3_b16_1024_sheet2_bce__timm_vit_base_patch16_dinov3.lvd1689m_1024_fold3_seed42.pt) | 342,646,598 | `a246dc7342c093b20c1e6431b99243eba244de686eeab4fdbb6d19f9ec3d7845` |
| [`convnext_small_768_rect_pl_all__convnext_small_768_foldall_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/convnext_small_768_rect_pl_all__convnext_small_768_foldall_seed42.pt) | 197,953,051 | `5a65e41412a3dffdb25243bf621ce43ca4e21fac64dcca966173049c4d2e4909` |
| [`convnext_small_768_sheet2_all__convnext_small_768_foldall_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/convnext_small_768_sheet2_all__convnext_small_768_foldall_seed42.pt) | 197,952,987 | `476537422e4fc9b4adf586c237100047b4f81ac53452012da6f72c8cb5315c32` |
| [`convnext_small_768_sheet2_s7_all__convnext_small_768_foldall_seed7.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/convnext_small_768_sheet2_s7_all__convnext_small_768_foldall_seed7.pt) | 197,952,637 | `8f594476d89f2da51047df5fb10a5e491eac0c1f851ab145f9cda466436a2fc7` |
| [`convnext_small_768_sheet2_bce_all__convnext_small_768_foldall_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/convnext_small_768_sheet2_bce_all__convnext_small_768_foldall_seed42.pt) | 197,948,187 | `350f5c8fd877115197489246be55cd2fe537f3546f16ef5a3d2b619d48599b7d` |
| [`efficientnet_v2_s_768_sheet2_all__efficientnet_v2_s_768_foldall_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/efficientnet_v2_s_768_sheet2_all__efficientnet_v2_s_768_foldall_seed42.pt) | 81,627,997 | `354369f21a49b51ef24bb1c9b8c7030b54a545dced3006dccc5b695df20cc218` |
| [`efficientnet_v2_s_768_sheet2_s7_all__efficientnet_v2_s_768_foldall_seed7.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/efficientnet_v2_s_768_sheet2_s7_all__efficientnet_v2_s_768_foldall_seed7.pt) | 81,627,207 | `a78a6ab82bcb0955b5ad0b7054c4b72d2a524c4a3a7690495e23966bf9450137` |
| [`efficientnet_v2_s_1024_sheet2_all__efficientnet_v2_s_1024_foldall_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/efficientnet_v2_s_1024_sheet2_all__efficientnet_v2_s_1024_foldall_seed42.pt) | 81,628,787 | `cdd818956dc506657f137d4ecd8111c65cb3c5ce028021fd7e415e8b3fffa736` |
| [`siglip2_b16_768_sheet2_bce_all__timm_vit_base_patch16_siglip_gap_512.v2_webli_768_foldall_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/siglip2_b16_768_sheet2_bce_all__timm_vit_base_patch16_siglip_gap_512.v2_webli_768_foldall_seed42.pt) | 345,810,356 | `c60634c1f68955309196bce71a414d7145b4958d4d860241731564f974b375fd` |
| [`siglip2_b16_768_sheet2_bce_s7_all__timm_vit_base_patch16_siglip_gap_512.v2_webli_768_foldall_seed7.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/siglip2_b16_768_sheet2_bce_s7_all__timm_vit_base_patch16_siglip_gap_512.v2_webli_768_foldall_seed7.pt) | 345,811,736 | `2fef1471163934e55da16c738369e68d7fa65d2c1da6367f37cff887aefb6a32` |
| [`dinov2_b14_768_sheet2_bce_all__timm_vit_base_patch14_reg4_dinov2.lvd142m_768_foldall_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/dinov2_b14_768_sheet2_bce_all__timm_vit_base_patch14_reg4_dinov2.lvd142m_768_foldall_seed42.pt) | 346,416,815 | `303aee5b71a2ae99a51016cbb9739dfee7b59908f0572934fd46094d0b2815a3` |
| [`dinov2_b14_768_sheet2_bce_ld75_all__timm_vit_base_patch14_reg4_dinov2.lvd142m_768_foldall_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/dinov2_b14_768_sheet2_bce_ld75_all__timm_vit_base_patch14_reg4_dinov2.lvd142m_768_foldall_seed42.pt) | 346,414,950 | `bbc75cee52615a86804c3b5fc68f6b07d23ca80f01b18323ac2c38a6c2b9a4e7` |
| [`dinov2_b14_768_sheet2_bce_ld75_s7_all__timm_vit_base_patch14_reg4_dinov2.lvd142m_768_foldall_seed7.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/dinov2_b14_768_sheet2_bce_ld75_s7_all__timm_vit_base_patch14_reg4_dinov2.lvd142m_768_foldall_seed7.pt) | 346,417,133 | `52e276f5f0da3d064597409ef3565444e4380722b6787f185e22aadd10d50519` |
| [`dinov2_b14_1024_sheet2_bce_ld75_all__timm_vit_base_patch14_reg4_dinov2.lvd142m_1024_foldall_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/dinov2_b14_1024_sheet2_bce_ld75_all__timm_vit_base_patch14_reg4_dinov2.lvd142m_1024_foldall_seed42.pt) | 346,416,998 | `860e043da9cebc9eb58d4dcecb4415f366244d62912c2199fbde0c7f8f30e5ed` |
| [`dinov3_b16_768_sheet2_bce_all__timm_vit_base_patch16_dinov3.lvd1689m_768_foldall_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/dinov3_b16_768_sheet2_bce_all__timm_vit_base_patch16_dinov3.lvd1689m_768_foldall_seed42.pt) | 342,644,959 | `17c274f14f68565bebf8bc3f2f86ca5cfc8b8a61f81aa8baca2d04afe9dbe672` |
| [`dinov3_b16_768_sheet2_bce_ld75_all__timm_vit_base_patch16_dinov3.lvd1689m_768_foldall_seed42.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/dinov3_b16_768_sheet2_bce_ld75_all__timm_vit_base_patch16_dinov3.lvd1689m_768_foldall_seed42.pt) | 342,645,023 | `4bd2f78a416123900669095e2b91b31827006ed26bf51739c2514ca595a96d24` |
| [`sheet__heat.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/sheet__heat.pt) | 45,830,819 | `a54f7793c25791994ef53386312c11f4cf276ca16856b3ad02958e556815e4c3` |
| [`sheet__sheet.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/sheet__sheet.pt) | 44,793,995 | `6673d8a67dce328417acde4cdfa07a46f78112e8c9c0e68f7cc8f6ef36c2e13b` |
| [`sheet__heat640.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/sheet__heat640.pt) | 45,837,755 | `29734257630b8a78c02dc890009c28fb2d370785da59c294d8aa2812aec85244` |
| [`blend22_members.tar.gz`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.0/blend22_members.tar.gz) | 1,214,394 | `a40496a57e50786786a335f9388e85e44fa0ce355c612773db5fd2ba22f6f88e` |

</details>

The selected submission, blend24 ([`configs/blend24.yaml`](configs/blend24.yaml)), uses the same 107
networks and three detectors; the release
[`v2.1`](https://github.com/c9n6zk/snap-or-retake/releases/tag/v2.1) adds what it needs beyond them:
the orientation check (`models/sheet/orient.pt`; `orient_h0.pt` and `orient_h1.pt`, each trained
without the pages of one `layout_id` parity, gave the validation its upright sheets) and
`blend24_members.tar.gz`, the four validation files of every fold member (`models/<x>_ttav5/` for the
sheet members) and the test prediction of every member, from which `scripts/final_blend.py
configs/blend24.yaml` scores the fold blend and rebuilds the uploaded submission byte for byte (checked
from a clean checkout). `TAG=v2.1 scripts/fetch_checkpoints.sh` fetches them and checks them against
[`release/v2.1.sha256`](release/v2.1.sha256). The markers' search has no weights.

| asset of `v2.1` | bytes | SHA-256 |
|---|---:|---|
| [`sheet__orient.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.1/sheet__orient.pt) | 44,778,635 | `12df24091e2b4e241097f91893b721b12ca70a0df036ee52d6e5baff35f52c2b` |
| [`sheet__orient_h0.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.1/sheet__orient_h0.pt) | 44,778,891 | `5bbefcfb37d29094da854781a01e52032576acbddcf717e294a582f641b2082f` |
| [`sheet__orient_h1.pt`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.1/sheet__orient_h1.pt) | 44,778,891 | `d66e505f5f49a4ce8dc4ea6a3d270475edaf287f670daeb3c0549d90d9c074ab` |
| [`blend24_members.tar.gz`](https://github.com/c9n6zk/snap-or-retake/releases/download/v2.1/blend24_members.tar.gz) | 1,213,357 | `332dabd536d0d058d24e8dc902d4dfb4e91083351821090e82e70d43b5c375de` |

The twelve checkpoints of the first version are the assets of the release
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
| `src/markers.py` | the painted-out markers found in the local noise map without training, and the sheet warped onto them (the fourth view) |
| `src/orient.py` | the self-supervised orientation check and the upright caches (`<view>u`) |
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
