# Detector and pipeline (Member 2)

Finds traffic signs in a full RGB frame (`detect`), then crops and names each one with the classifier (`run_pipeline`).

## Files

| File | Issue | What it does |
|---|---|---|
| `prepare_gtsdb.py` | M2-01 | Converts GTSDB to YOLO format with one class `sign`, writes `data_gtsdb.yaml`, the split lists and a check figure. |
| `data_gtsdb.yaml` | M2-01 | Dataset file for ultralytics. Paths are relative to the repo root. |
| `splits/gtsdb_{train,val}.txt` | M2-01 | Image names in each split, so everyone uses the same split. |
| `train.py` | M2-02 | Trains a small YOLO model on GTSDB, copies the best weights to `weights/best.pt`, writes val metrics to `report/results/detector.csv`. |
| `train_colab.ipynb` | M2-02 | The same training on a free Colab GPU, for machines without an NVIDIA GPU. |

## Data setup

1. Download GTSDB (German Traffic Sign Detection Benchmark). Either works:
   - Kaggle copy "GTSDB_Train_and_Test" (JPG images with YOLO labels, `Train/` and `Test/` folders). This is the one the team uses.
   - The official download from https://benchmark.ini.rub.de/gtsdb_dataset.html (PPM images and `gt.txt`).
2. Extract it into `data/gtsdb/` in the repo (`mkdir data/gtsdb` first). Any folder depth is fine; the script finds it. `data/` is in `.gitignore`, so every member keeps their own copy.
3. From the repo root:

```
python -m detector.prepare_gtsdb
```

Output: `data/gtsdb_yolo/{images,labels}/{train,val}/`, `data/gtsdb_yolo/boxes_gtsrb.csv` (every box with its original GTSRB class, for the end-to-end evaluation), `detector/data_gtsdb.yaml`, `detector/splits/`, `report/figures/m2_gtsdb_check.png`. Takes a few seconds to a couple of minutes. Running it again rebuilds the output from scratch.

Set `DATA_ROOT` to use a data folder other than `./data`.

### Assumptions made in `prepare_gtsdb.py`

- Split: the official GTSDB split. Kaggle `Train` (600 images) becomes `train`, Kaggle `Test` (300 images) becomes `val`. For the official download, images 00000-00599 are `train` and 00600-00899 are `val`. If neither applies, 80/20 by image with seed 42.
- JPG images are copied unchanged; only PPM images are converted to PNG (converting JPG to PNG adds size, not quality).
- Image sizes are read from the files. Boxes are clipped to the image; boxes that are empty after clipping are dropped and counted.
- Images without signs get an empty label file, which YOLO uses as background.
- All 43 GTSRB classes become one class, `sign` (id 0). The original class stays in `boxes_gtsrb.csv`.

### Dataset counts (Kaggle copy)

| Split | Images | Label files | Boxes | Images without signs | Box width px (min / median / max) |
|---|---|---|---|---|---|
| train | 600 | 600 | 506 | 94 | 16 / 39 / 127 |
| val | 300 | 300 | 361 | 65 | 16 / 37 / 124 |

Signs are small (median about 38 px wide in 1360 x 800 frames), which is why training uses a larger image size than 640.

## Train (M2-02)

From the repo root, after `prepare_gtsdb`:

```
python -m detector.train --epochs 1 --imgsz 320 --fraction 0.1 --name smoke   # 1-minute test
python -m detector.train                                                      # full run
python -m detector.train --eval-only                                          # evaluate weights/best.pt
```

Defaults: `yolo11n.pt` (COCO-pretrained), `--imgsz 960`, `--epochs 50`, early stopping after 15 epochs without improvement, batch 16 on a GPU and 8 on a CPU, seed 42, deterministic. Each run goes to `detector/runs/<name>/` (not committed). After training, the best weights are copied to `detector/weights/best.pt`, the run is evaluated on the val split, and precision, recall, mAP50 and mAP50-95 are appended to `report/results/detector.csv`. The curves go to `report/figures/m2_train_curves.png`.

No NVIDIA GPU: open `detector/train_colab.ipynb` in Colab (instructions inside), then download `best.pt` into `detector/weights/` and run `--eval-only` locally to write the CSV.

Assumptions: the "validation set" is the GTSDB val split above, which is also used to pick the best epoch, so the numbers are slightly optimistic. Precision and recall are at the confidence with the best F1 (ultralytics default); mAP50 is at IoU 0.5.

### Results (GTSDB val)

| Run | Model | imgsz | Epochs | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|---|
| (filled in after training) | | | | | | | |

## Weights

`best.pt` is not committed. After training (M2-02) it goes in the shared Drive folder `Detector/`:
https://drive.google.com/drive/folders/1KQEfQ0OXF5Id-ErJ451UJvRxITddxqTJ?usp=drive_link
