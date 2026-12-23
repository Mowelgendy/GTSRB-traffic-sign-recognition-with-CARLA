# Classifier (Member 1)

> Files of single experiments that this page mentions (`m1_*.json`, `m1_curves_*`, `m1_cure_*`, validation figures, figures of `ft_carla_cure_synth`) are in the branch [`main`](https://github.com/Mowelgendy/GTSRB-traffic-sign-recognition-with-CARLA/tree/main). This branch keeps the final ones.

Names a traffic sign from a crop. Input: RGB crop, any size. Output: GTSRB class id (0 to 42) and a confidence.

## Files

| File | What it does |
|---|---|
| `data.py` | Loads GTSRB, crops each sign with the shared 10% margin, resizes to 64 x 64, splits train and validation by track. |
| `augment.py` | Random rotation, zoom, shift, brightness, darkening, blur and noise. Training images only. No flips. |
| `model.py` | `SmallCNN`: 3 blocks of (2 x conv, BatchNorm, ReLU, max-pool), a 4 x 4 grid, a hidden layer, dropout, 43 outputs. Mean and std normalization is inside the model. |
| `train.py` | Training loop. Saves `best.pt`, `metrics.json`, `curves.png` in `classifier/runs/<name>/`. |
| `splits/` | The train, validation and test lists, so everyone uses the same split. |
| `ablation_report.py` | Builds the augmentation ablation table and figure from the run files (M1-04). |
| `compare_report.py` | Builds a comparison table and figure for any group of finished runs (M1-05). |
| `evaluate.py` | Accuracy, per-class scores, confusion matrix and error pictures on validation or test (M1-06). The test split needs `--final`. |

## Data setup

Download GTSRB from Kaggle (https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign) and unzip it into `data/gtsrb/` (it must contain `Train/`, `Test/`, `Train.csv`, `Test.csv`). `data/` is not in git. On Windows, `tar -xf archive.zip -C data/gtsrb` is much faster than Explorer.

## Train

```
python -m classifier.train --aug-strength 0.5 --name v2_aug50
```

Defaults: AdamW, 20 epochs, learning rate 1e-3 with cosine decay, batch size 128, label smoothing 0.1, early stopping after 5 epochs without improvement, seed 42. Options: `--optimizer adam|rmsprop|adamw`, `--aug-strength`, `--weighted-loss`, `--eval-test` (test set, use once at the end).

NVIDIA GPU: the default `pip install torch` on Windows gives the CPU build. Install the CUDA build instead, for example
`pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126`.

## Results (validation set, seed 42)

| Run | Parameters | Augmentation | Best val accuracy | Best epoch |
|---|---|---|---|---|
| `baseline_v1` (1 conv per block, average pooling) | 99,019 | 1.0 | 77.27% | 19 / 20 |
| `v2_aug100` | 823,051 | 1.0 | 99.58% | 10 (early stop at 15) |
| `v2_aug50` (**selected**) | 823,051 | 0.5 | **99.66%** | 18 / 20 |

The first model underfit: its head averaged the whole image into 128 numbers and lost where features sit in the sign. The second model keeps a 4 x 4 grid and uses two convolutions per block. The gap between `v2_aug100` and `v2_aug50` is about 6 images of 7,830, which is noise. Test-set accuracy was measured once, at the end (see M1-06 below).

Curves and metrics: `report/figures/m1_curves_*.png`, `report/results/m1_*.json`.

### Augmentation ablation (M1-04)

Same model, seed 42, 20 epochs, validation set only. Only `--aug-strength` changed. Early stopping can end a run before epoch 20. Table and figure come from `python -m classifier.ablation_report` (`report/results/m1_aug_ablation.csv`, `report/figures/m1_aug_ablation.png`).

| Strength | Val acc (%) | Best epoch | Train acc (%) | Gap |
|---|---|---|---|---|
| 0.0 (none) | 99.27 | 8 | 100.0 | 0.72 |
| 0.25 | 99.51 | 18 | 99.99 | 0.48 |
| 0.5 | 99.66 | 18 | 99.87 | 0.21 |
| 1.0 | 99.58 | 10 | 98.82 | -0.76 |
| 1.5 | 99.63 | 20 | 97.40 | -2.23 |

- Without augmentation the model reaches 100% train accuracy by epoch 8 and stops improving: it overfits the training tracks. Validation is 0.4 points lower than at strength 0.5.
- Strength 0.5 gives the best validation accuracy and the smallest gap, so it is the selected model.
- Strengths 0.5, 1.0 and 1.5 differ by less than 0.1 points (about 8 images), which is within the noise of a single seed, so we do not rank them.
- Strong augmentation lowers train accuracy (97.4% at 1.5) because the training images become harder. The 1.5 run was still improving at epoch 20.
- GTSRB validation is easy, so it cannot show the full value of stronger augmentation. We test it again on CARLA crops in M1-07 and M1-08.

### Optimizers, learning rate and model (M1-05)

All runs: validation set only, seed 42, 20 epochs, augmentation strength 0.5, batch 128. Tables and figures come from `python -m classifier.compare_report` (`report/results/m1_compare_*.csv`, `report/figures/m1_compare_*.png`). `v2_aug50` is the AdamW run from M1-04.

**Optimizers** (SmallCNN, lr 1e-3; SGD uses lr 1e-2 with momentum 0.9)

| Run | Optimizer | Val acc (%) | Best epoch |
|---|---|---|---|
| opt_adam | Adam | 99.73 | 10 |
| opt_rmsprop | RMSprop | 99.67 | 20 |
| v2_aug50 | AdamW | 99.66 | 18 |
| opt_sgd | SGD | 99.55 | 9 |

All four are within 0.18 points (about 14 images), so the differences are small for one seed. Adam is nominally best and reaches its best epoch early. SGD is the lowest.

**Learning rate** (SmallCNN, Adam)

| Run | lr | Val acc (%) | Best epoch |
|---|---|---|---|
| opt_adam | 1e-3 | 99.73 | 10 |
| lr_1e-2 | 1e-2 | 99.49 | 20 |
| lr_1e-4 | 1e-4 | 98.76 | 20 |

1e-3 is clearly best. 1e-2 takes steps that are too large; 1e-4 is too slow and was still improving at epoch 20.

**Model** (Adam, lr 1e-3)

| Run | Model | Parameters | Val acc (%) | Seconds per epoch |
|---|---|---|---|---|
| opt_adam | SmallCNN | 0.82 M | 99.73 | 16.9 |
| res18_pretrained | ResNet-18, ImageNet weights | 11.2 M | 99.48 | 15.3 |
| res18_scratch | ResNet-18, random weights | 11.2 M | 98.81 | 14.8 |

Our SmallCNN is better than ResNet-18 with 14 times fewer parameters. Seconds per epoch are similar because the epoch time is mostly image loading and augmentation, so they say nothing about inference speed. ResNet-18 is built for 224 px images; our crops are 64 px, which may be why it does worse (a guess, not tested).

**Final model:** SmallCNN, Adam, lr 1e-3, augmentation 0.5 (run `opt_adam`, 99.73% validation). It has the highest validation accuracy. The gain over the earlier AdamW model is about 5 images, so both are equally good in practice; the test set in M1-06 gives the real number.

### Test-set evaluation (M1-06)

Final model (`opt_adam`: SmallCNN, Adam, lr 1e-3, augmentation 0.5), run once on the official GTSRB test set (12,630 images) with `python -m classifier.evaluate --split test --final`. Nothing was changed after this run. A dry run on the validation set first gave 99.73%, the same as training, which confirmed the script.

| Split | Images | Accuracy | Errors | Macro F1 |
|---|---|---|---|---|
| Validation | 7,830 | 99.73% | 21 | 0.9952 |
| **Test** | 12,630 | **99.67%** | 42 | 0.9955 |

Files: `report/results/m1_test.json`, `report/results/m1_per_class_test.csv`, `report/figures/m1_confusion_test.png`, `m1_per_class_test.png`, `m1_errors_test.png`.

- Test accuracy is 0.06 points below validation, so choosing the model on validation did not inflate the result.
- The most frequent mistakes are between signs that look alike: General caution against Traffic signals (6), Speed limit 60 against 80 (5), End of speed limit 80 against End of no passing by vehicles over 3.5 tons (5), and Priority road against No vehicles (7).
- In `m1_errors_test.png` the picture itself is often the problem. The Priority road mistakes are over-exposed photos where the sign is a white diamond with no yellow left; the End of speed limit 80 mistakes are almost black; the Speed limit 60 and 50 mistakes have blurry or dark digits. The General caution mistakes are clear triangles, but the thin "!" looks like the dots of Traffic signals at 64 x 64 pixels. In most cases a person would also struggle.
- Confidence is a useful signal: the mean confidence is 0.87 when the answer is right and 0.34 when it is wrong. With the pipeline threshold of 0.50, 32 of the 42 errors are rejected and 10 are not.
- The cost of that threshold: 3.0% of all test images fall below 0.50 and would be rejected, including some correct ones.
- GTSRB test images are clear photographs. CARLA crops are smaller and blurrier, so this accuracy is an upper bound for the live demo; M1-07 and M1-08 measure the real drop.

### Extra: frame check and enhancement (`preprocess/`)

`preprocess/enhance.py` checks a frame first (mean brightness, and contrast as the 95th minus the 5th percentile of grey). A good frame passes through untouched; a dark frame gets a gamma curve and a flat one a capped contrast stretch. `detector/pipeline.py` can run it before the detector (`--enhance`, `set_enhancement(True)`, or `PIPELINE_ENHANCE=on`; **off by default**). `python -m classifier.evaluate --enhance` classifies each image through the check, and also without it for the images it changes, so it counts what the step fixed and what it broke.

Validation set, final model (baseline 99.73%, 7,830 images). The thresholds are the mean grey below which an image counts as dark and the contrast below which it counts as flat:

| Dark / flat | Images changed | Fixed | Broken | Accuracy (%) |
|---|---|---|---|---|
| 60 / 80 | 3,594 (46%) | 5 | 19 | 99.55 |
| 40 / 50 | 2,238 (29%) | 4 | 18 | 99.55 |
| 30 / 30 | 1,400 (18%) | 2 | 14 | 99.58 |
| 20 / 20 | 578 (7%) | 1 | 6 | 99.67 |

- On GTSRB the enhancement never helps: at every threshold it breaks more images than it fixes. Stricter thresholds only touch fewer images.
- The classifier is already 99.3% accurate on the dark images before enhancement (it trained with darkening augmentation), so there is little to fix.
- The new mistakes are mostly Yield, Go straight or right and Turn left ahead predicted as Roundabout mandatory. A likely reason is that strong brightening amplifies noise and colour shifts in tiny crops (not confirmed).
- Decision on GTSRB: leave it off. It was tested again on CARLA in M1-07 (next section).

#### M1-07: tested on CARLA (decision: off)

**Question.** Does frame enhancement raise the result on CARLA frames, for the classifier or for the detector? Rule written before the numbers: keep it on for a weather only if it raises the CARLA val result there and does not lower GTSRB validation; otherwise it stays off.

**Method.** The same frames and boxes with and without `enhance_frame` (thresholds in `preprocess/enhance_config.json`, unchanged: dark below 60, flat below 80). The classifier is `best_carla.pt` (md5 52956d1d...), the detector `r1_mixed` (md5 2e3609a3..., round 1 of M2-07), the detection threshold 0.10 and the classification threshold 0.50. Splits: carla_full val and extra_val (Town02, Town03, Town10HD, never seen by any model). Test splits were not used. Scripts: `preprocess/enhance_carla_crops.py` (classifier) and `preprocess/enhance_carla_detector.py` (detector); results: `report/results/m1_enhance_carla_*.csv`.

| Test | Without | With | Fixed | Broken |
|---|---|---|---|---|
| Classifier, carla_full val, 247 signs, read (right class, confidence 0.50 or more) | 0.984 | 0.980 | 0 | 1 |
| Classifier, extra_val, 350 signs of 16 px or more | 0.989 | 0.989 | 0 | 0 |
| Detector, carla_full val, 285 boxes, recall at 0.10 | 0.993 | 0.993 | 0 | 0 |
| Detector, extra_val, 469 boxes of 16 px or more, recall at 0.10 | 0.906 | 0.904 | 0 | 1 |

- **It does not help in any weather.** Across clear, cloudy, rain, dusk and night it fixed no sign and no box, and broke one sign on carla_full val, one box on extra_val (dusk) and one sign in rain on extra_val. In the frames that enhancement changed (47 of 239 on val, 67 of 400 on extra_val for the classifier), the result is the same or lower (classifier on carla_full val: 0.959 without, 0.939 with; detector on extra_val: recall 0.891 without, 0.875 with, and more false boxes per image, 0.013 against 0.038).
- **The dark case does not occur on CARLA.** The night frames are not dark (median mean grey 136, lowest 122 on val), because the camera adjusts its exposure. Only the contrast stretch fires, in rain and cloudy frames.
- **The gap on the blind towns is size, not weather.** On extra_val the classifier reads 0.989 of the signs 16 px wide or more and only 0.459 of the 109 narrower ones. Detector recall is the same in rain (0.897) and night (0.914) as in clear (0.903), so there is no weather gap for a targeted fix (sharpen or highlight compression) to close, and none was added.
- **Decision: enhancement stays off** (the default) for every weather. The GTSDB check was not repeated because nothing changed. The carla_full test (Town15) was not used in this issue; the final run (M3-12) reports it once with enhancement off.
- **Limit.** CARLA val is optimistic for the classifier (its epoch was chosen there); extra_val is not. The effect could differ on real photographs of rain or night, which this project does not have.

## Weights

`best.pt` is not committed. Download it from the shared Drive and put it in `classifier/weights/best.pt`.

Shared Drive folder: https://drive.google.com/drive/folders/1KQEfQ0OXF5Id-ErJ451UJvRxITddxqTJ?usp=drive_link

Files in `Classifier/`, each about 3.3 MB:

| File | Model | Use |
|---|---|---|
| `best_carla_v2.pt` | `ft_unknown`: the `ft_carla_cure_synth` recipe plus speed limits 40 and 90 as "unknown" (M1-08, last section) | **Final classifier for the pipeline and the live demo.** md5 `6e317ca80ae05ce30b6fd11365a3cf73`. Save it as `classifier/weights/best.pt`. |
| `best_carla.pt` | `ft_carla_cure_synth` (fine-tuned for CARLA, see below) | The classifier before M1-08. It read 17% of the speed limit 90 plates as a sign (mostly speed limit 30). Kept for comparison. md5 `52956d1dd301c16476a051d5d22d4479`. |
| `best.pt` | `opt_adam` (GTSRB only, 99.73% validation) | Reference for the GTSRB-only numbers (M1-06). Keep it as `classifier/weights/best_gtsrb.pt`. **`finetune.py` starts from this file**, not from `best.pt`. |

The same Drive folder also has `Detector/` (Member 2) and `Carla data/` (Member 3).

## Extra: CURE-TSR, CARLA crops and the final classifier

Scripts and CURE-TSR results are in [`dataprep/README.md`](../dataprep/README.md). This section is the result: the classifier that went into the CARLA pipeline. Since M1-08 the final classifier is `best_carla_v2.pt` (last section); the numbers below are for the one before it.

### What was done

`opt_adam` (99.73% on GTSRB) was fine-tuned, not retrained: Adam, learning rate 1e-4, batch 128, 10 epochs, label smoothing 0.1, augmentation 0.5, seed 42 (`classifier/finetune.py`). Training data of the final model:

| Source | Images | Why |
|---|---|---|
| GTSRB train | 31,379 | keep what the model already knows |
| CURE-TSR (Real and Unreal) | 12,333 | blur, rain, darkness (clean + 2 random challenge versions per base image) |
| CARLA train crops (full dataset, Member 3) | 1,070 (repeated 3 times) | CARLA's own signs: round and rectangular speed limits, stop, yield |
| Synthetic rectangular speed limit plates | 1,600 | CARLA has real rectangular plates only for 30 and 60; these show every number (20, 30, 50, 60, 70, 80, 100, 120) on the same plate style, so the number has to be read (`dataprep/synth_plates.py`, training only) |

Rules: a checkpoint is saved only if GTSRB validation stays at or above 99%; the CARLA test split, the CURE test sets and the GTSRB test set are never read during training; the best epoch is chosen on validation only (epoch 10 here).

### Why a fine-tune was needed

On CARLA crops (train and val, 1,317 crops) the GTSRB-only model got 52%. Stop and yield were fine (100% and 99%), but round speed limit 60 was read as 50 and the white rectangular US plates (more than half of CARLA's speed limit crops) were wrong almost every time (rectangular 60: 0.4%). Detector and classifier cannot fix this on GTSRB data alone because GTSRB has no such plates.

### Results

**CARLA test split** (Town15, 274 crops, a town that is in no other split; it has only rectangular speed limits, no speed limit 60 and no round signs):

| Class (crops) | `opt_adam` | `ft_cure_plain` (CURE only) | `ft_carla_cure` | **`ft_carla_cure_synth` (final)** |
|---|---|---|---|---|
| Stop (73) | 94.5% | 100% | 100% | **100%** |
| Yield (78, indicative) | 98.7% | 100% | 100% | **100%** |
| Speed limit 30, rectangle (52) | 34.6% | 61.5% | 100% | **98.1%** |
| Speed limit 50, rectangle (71) | 1.4% | 9.9% | 0% | **70.4%** |
| All (274) | 60.2% | 69.3% | 74.1% | **92.0%** |

Without class 2 the final model gets 202 of 203 (99.5%), in every weather type.

**New town, no test data used** (train on the CARLA crops of the other towns, validate on the held-out town; `finetune.py --carla-holdout`):

| Held-out town (crops) | `opt_adam` before | CARLA only | CARLA + CURE | CARLA + CURE + plates |
|---|---|---|---|---|
| Town04: round 30, round 60, rectangular 60 (337) | 53.4% | 98.2% | 97.9% | 97.9% |
| Town05: mixed speed limits, stop (381) | 43.6% | 99.7% | 99.7% | 99.7% |

The normal CARLA validation split (247 crops) reaches 99.6%, but it shares towns with train, so the same sign plates appear in both; the held-out towns are the honest number.

**GTSRB** (the model must not forget what it had):

| Split | `opt_adam` | Final |
|---|---|---|
| Validation (7,830) | 99.73% (21 errors) | 99.63% (29 errors) |
| Test (12,630) | 99.67% (42 errors) | 99.47% (67 errors) |
| Wrong answers with confidence 0.50 or more (test) | 10 | 5 |

The 25 extra test errors are concentrated in two small classes: End of no passing for heavy vehicles (0 to 13 errors, 90 images) and End of speed limit 80 (5 to 16 errors, 150 images). The extra data has none of these signs; this is the likely reason, but it was not tested. With the pipeline threshold of 0.50 the final model makes fewer confident mistakes (5 against 10).

**CURE-TSR, validation split** (not the test sets, which were already scored five times): `opt_adam` 72.9% (Real) and 61.2% (Unreal); final 96.7% and 99.2%.

Files: `report/results/ft_carla_cure_synth/` (GTSRB val and test evaluation, and `carla_eval/` with the CARLA crop evaluations of every model above) and `report/figures/ft_carla_cure_synth/`. Training runs and curves are in `classifier/runs/` (not committed).

### Limits, stated openly

- **Speed limit 50 is only partly solved.** The final model is right for 70% of the real rectangular 50s, but with low confidence (median 0.33 for the correct ones). With the pipeline threshold of 0.50 only 4 of 71 would be accepted. Class 2 exists in CARLA only in Town15 (10 physical signs, test split), so it has no real training examples; only the synthetic plates and GTSRB teach it.
- **The test split was looked at once per candidate** (`opt_adam`, `ft_cure_plain`, `ft_carla_cure`, final) to compare them. The synthetic plates were added after the test showed that class 2 failed, so the class 2 result is not a fully blind number. The other classes were never tuned on the test crops.
- **The CARLA test split covers only four classes** (30 rectangular, 50 rectangular, stop, yield). Round speed limits and speed limit 60 are checked on validation and on the held-out towns only.
- **The GTSRB test set was used twice** (M1-06 for `opt_adam`, and once for the final model as a confirmation). The model was chosen on validation, CURE and CARLA data, not on those numbers.
- **Sample sizes are small:** yield has 78 test crops (under 100, indicative) and CARLA validation has 247.
- **Crops come from automatic labels** in a simulator; signs smaller than 16 px are not labelled, so very distant signs are not measured.

### Reproduce

```
python -m dataprep.synth_plates --out ../datasets/synth/plates_seed42.npz
python -m classifier.finetune --name ft_carla_cure_synth --carla ../datasets/carla_full --cure-raw ../datasets/CURE-TSR_raw --synth ../datasets/synth/plates_seed42.npz --p-blur 0 --p-small 0
python -m classifier.evaluate --weights classifier/runs/ft_carla_cure_synth/best.pt --split test --final --results-dir report/results/ft_carla_cure_synth --figures-dir report/figures/ft_carla_cure_synth
python -m dataprep.eval_carla --carla ../datasets/carla_full --weights classifier/runs/ft_carla_cure_synth/best.pt --tag final
```

The last command reads all splits; for the test split look at it only once, after the model is chosen. CARLA dataset reference: zip MD5 `DEC3873ED5AF939D6ADF80B94C4AA15F` (2,100 frames, 1,591 crops).

## M1-08: speed limits 40 and 90 must not be read as 30

**Problem.** M3-08 measured the pipeline on towns no model had seen. 11 of 76 plates of speed limit 90 that the detector found were read as speed limit 30 (14.5%; limit 5%), with confidence 0.50 to 0.85, and 8 of the 11 were at night. Speed limits 40 and 90 are not GTSRB classes, so the pipeline should stay silent on them. The GTSRB-only classifier is not a solution: it never reads them as a sign, but it reads only 3 of 76 speed limit 60 signs in CARLA.

**Method.** The rule was committed before the training (`report/m1_unknown_decision_rule.md`). Same recipe as `ft_carla_cure_synth` (same start weights, data, seed 42, 10 epochs), plus the 238 crops of speed limits 40 and 90 of `carla_extra` extra_train (16 px or more). For these crops the target is uniform over the 43 classes, so the model learns to be unsure. No class was added and `common/` is not changed. All 58 crops of Town05 were held out. The epoch was chosen as before (best mean validation score); extra_val and Town05 were not used to choose it. Training graph: `report/figures/m1_unknown_training.png`.

**Result.** Classifier alone, on the crops of the label boxes (10% margin, 16 px or more). "Read as a sign" = confidence 0.50 or more with any class. Table: `report/results/m1_unknown_eval.csv`; training record: `report/results/m1_unknown_training.json`.

| Check | `best_carla` (before) | `best_carla_v2` (new) | Rule |
|---|---|---|---|
| extra_val, 40/90 read as a sign (82 crops) | 0.171 | **0.000** | under 0.05 |
| of which at night (15 crops) | 0.600 | 0.000 | |
| Town05 held out, 40/90 read as a sign (58 crops) | 0.448 | **0.000** | under 0.10 |
| of which speed limit 40 (43 crops) | 0.581 | 0.000 | |
| extra_val, real signs read (350: 30, 60, stop) | 0.989 | 0.989 | within 0.01 |
| carla_full val, real signs read (247) | 0.984 | 0.988 | within 0.01 |
| GTSRB validation accuracy | | 0.9963 | 0.99 or more |

**GTSRB test set, run once after the model was final (M1-10):** 99.53% (59 errors of 12,630), macro F1 0.9919, 5 errors with confidence 0.50 or more. `best_carla` had 99.47% (67 errors). Nothing was changed after this run. Files: `report/results/ft_unknown/` and `report/figures/ft_unknown/`.

Every point of the rule holds, so `best_carla_v2` is accepted. On extra_val every class is read as often as before (30 round 0.992, 30 rectangle 0.973, 60 round 0.974, stop 1.000). The new model is unsure on the plates it was trained to ignore: their mean confidence fell from 0.22 to about 0.04 (0.023 would be "no idea" among 43 classes).

**Limits.**
- The 82 extra_val crops come from only 4 physical speed limit 90 signs. Speed limit 40 is checked on one held-out town only (Town05), because extra_val has none.
- Speed limit 50 is not measured here: it exists only in Town15, which stays closed until the final run (M3-12). The new model is more careful on rectangular plates, so M3-12 reports the 50 for both models.
- This is the classifier alone. The number for the whole pipeline (detector and classifier) comes from the re-measure on the blind towns after the detector round (M2-12).
- The plates without a CARLA type were not used (decision of M3-08).

**Reproduce** (from the repository root; paths as in the section above):

```powershell
python -m classifier.finetune --name ft_unknown --carla ../datasets/carla_full --cure-raw ../datasets/CURE-TSR_raw --synth ../datasets/synth/plates_seed42.npz --p-blur 0 --p-small 0 --unknown ../datasets/carla_extra/carla_extra
python -m classifier.unknown_eval --baseline classifier/runs/ft_carla_cure_synth/best.pt --new classifier/runs/ft_unknown/best.pt --run classifier/runs/ft_unknown --extra ../datasets/carla_extra/carla_extra --full ../datasets/carla_full
python -m classifier.plot_run --run classifier/runs/ft_unknown --figure report/figures/m1_unknown_training.png --unknown-before 0.0
```
