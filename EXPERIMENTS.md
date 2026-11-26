# Experiment log

It is already at the root of your repository; fill it in as you go.

**What counts as a step.** One change to the data handling, the network, the
training or the prediction, applied on top of the previous step, with the
reason you expected it to help. Another seed, a rerun or the same change twice
is not a step. An ensemble counts once, however many models are in it.

**What counts as an improvement.** The out-of-fold RMSE of the four
`group_strict` folds (the four `*_val.csv` files pooled, `eval_ok` rows) is
lower than the step before. The leaderboard does not count here.

The signature needs at least four steps that improved, in one chain from the
reference to your selected submission. Steps that did not help stay in the
table, marked "no", and the next step builds on the last one that did.

| # | change | why I expected it to help | config | fold 0 | fold 1 | fold 2 | fold 3 | out-of-fold | kept? |
|---|---|---|---|---|---|---|---|---|---|
| 0 | the reference, my own run (Mac GPU, MPS, seed 42; the slides' CUDA run gave 0.194) | | `configs/reference.yaml` | 0.1735 | 0.1836 | 0.2340 | 0.1802 | 0.1968 | yes |
| 1 | `train.epochs` 12 → 16 | the network underfits (lab 4: the training RMSE stayed above the validation RMSE), so more epochs should help; lab 4 saw −0.004 from 12 to 16 on one fold | `configs/ep16.yaml` | 0.1712 | 0.1826 | 0.2274 | 0.1735 | 0.1920 | yes (−0.0048; lower on all four folds; one seed, so a gain of about the size of the seed noise) |
| 2 | `model.widths` [8,16,32,64] → [16,32,64,128], on top of row 1 | lab 4: the network underfits and its training RMSE stayed above validation, so more capacity should help | `configs/ep16_wide.yaml` | 0.1724 | 0.1869 | 0.2252 | 0.1746 | 0.1925 | no (+0.0005 against row 1; worse on three of the four folds; the next step builds on row 1) |
| 3 | `train.weight_decay` 0.05 → 0.2, on top of row 1 | a stronger pull of the weights towards zero should make the filters less specific to the training pages | `configs/ep16_wd02.yaml` | 0.1714 | 0.1851 | 0.2295 | 0.1727 | 0.1930 | no (+0.0010 against row 1; worse on three of the four folds; the network underfits, so there was little to regularise) |
| 4 | `train.epochs` 16 → 24, on top of row 1 (rows 2 and 3 were "no", so the chain is 0 → 1 → 4) | the network still underfits: the 12 → 16 step helped on every fold, and the training RMSE was still above validation | `configs/ep24.yaml` | 0.1645 | 0.1697 | 0.2272 | 0.1724 | 0.1882 | yes (−0.0038 against row 1; lower on all four folds, though fold 2 only by 0.0002; one seed) |
| 5 | `train.lr` 2e-3 → 4e-3, on top of row 4 | with the network still underfitting, bigger steps might get further in the same number of epochs | `configs/ep24_lr4.yaml` | 0.1628 | 0.1796 | 0.2297 | 0.1727 | 0.1905 | no (+0.0023 against row 4; better only on fold 0; the next step builds on row 4) |
| 6 | pretrained ResNet-18, 512 px: the network SmallCNN → torchvision's ResNet-18 with its public ImageNet weights (`weights="DEFAULT"`), lab 4's head on top, all of it fine-tuned (`freeze: none`); lr 3e-4, weight decay 0.01, batch 16, 12 epochs. Builds on row 4's chain (0 → 1 → 4 → 6); it replaces the network, so the 24 epochs and lr 2e-3 of row 4 do not carry over | the 25 k-weight network learned everything from 1841 photographs and underfits (rows 1–5: more epochs helped, wider and stronger decay did not); a network that already learned to see edges, strokes and textures on 1.3 million photographs should need far less from our pages, and lecture 6 says fine-tuning is the default when the task is close to the source | `configs/resnet18.yaml` | 0.1390 | 0.1267 | 0.1632 | 0.1457 | 0.1465 | yes (−0.0417 against row 4's 0.1882; lower on all four folds, fold 2 by 0.064; one seed, but the gain is ten times the seed noise) |
| 7 | `train.lr` 3e-4 → 1e-3 (the new head's rate) with `train.backbone_lr` 1.0 → 0.3, so the pretrained backbone still learns at 3e-4; on top of row 6 (chain 0 → 1 → 4 → 6 → 7) | the head starts from tiny random weights while the backbone starts from good ones (lecture 6, part 5): the head can take bigger steps without moving the ImageNet weights more, so it should catch up faster in 12 epochs | `configs/resnet18_bb03.yaml` | 0.1420 | 0.1232 | 0.1619 | 0.1418 | 0.1449 | yes by the rule (−0.0016 against row 6's 0.1465; lower on three of the four folds, fold 0 is worse by 0.0030). A weak yes: the gain is smaller than the seed noise (about 0.004, rows 1 and 4), so one seed cannot tell it from a lucky run; the next step builds on this row, but the gain is not trusted on its own |
| 8 | `data.image_size` 512 → 768, on top of row 7 (chain 0 → 1 → 4 → 6 → 7 → 8) | the label measures how much text OCR loses, much of that is fine blur, and fine blur needs pixels (lab 4: 768 px beat 256 px by a wide margin; lab 6, extra E1) | `configs/resnet18_bb03_768.yaml` | 0.1317 | 0.1301 | 0.1662 | 0.1250 | 0.1405 | yes (−0.0044 against row 7's 0.1449), with a caveat: better on folds 0 and 3 (by 0.010 and 0.017), worse on folds 1 and 2 (by 0.007 and 0.004), and the pooled gain is only about the size of the seed noise; one seed. About 2.4 times the training time of 512 px |

**Selected submission:** step __, `submissions/<file>.csv`, public RMSE ____,
checkpoint `<path or link>`.
