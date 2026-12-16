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

The first model underfit: its head averaged the whole image into 128 numbers and lost where features sit in the sign. The second model keeps a 4 x 4 grid and uses two convolutions per block. The gap between `v2_aug100` and `v2_aug50` is about 6 images of 7,830, which is noise. Test-set accuracy is measured once, at the end.

Curves and metrics: `report/figures/m1_curves_*.png`, `report/results/m1_*.json`.

## Weights

`best.pt` is not committed. Download it from the shared Drive and put it in `classifier/weights/best.pt`.

Shared Drive folder: https://drive.google.com/drive/folders/1KQEfQ0OXF5Id-ErJ451UJvRxITddxqTJ?usp=drive_link

File: `Classifier/best.pt` inside that folder (run `v2_aug50`, 99.66% validation accuracy, about 3.2 MB).

The same Drive folder also has `Detector/` (Member 2) and `Carla data/` (Member 3).
