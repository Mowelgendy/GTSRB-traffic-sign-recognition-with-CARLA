# Classifier (Member 1)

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
- Decision: leave it off. It is tested again on CARLA crops in M1-07, where night and rain frames are much darker than GTSRB.

## Weights

`best.pt` is not committed. Download it from the shared Drive and put it in `classifier/weights/best.pt`.

Shared Drive folder: https://drive.google.com/drive/folders/1KQEfQ0OXF5Id-ErJ451UJvRxITddxqTJ?usp=drive_link

File: `Classifier/best.pt` inside that folder (run `opt_adam`: Adam, lr 1e-3, augmentation 0.5, 99.73% validation accuracy, about 3.2 MB).

The same Drive folder also has `Detector/` (Member 2) and `Carla data/` (Member 3).
