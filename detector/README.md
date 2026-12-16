# Detector and pipeline (Member 2)

Finds traffic signs in a full RGB frame (`detect`), then crops and names each one with the classifier (`run_pipeline`).

## Files

| File | Issue | What it does |
|---|---|---|
| `prepare_gtsdb.py` | M2-01 | Converts GTSDB to YOLO format with one class `sign`, writes `data_gtsdb.yaml`, the split lists and a check figure. |
| `data_gtsdb.yaml` | M2-01 | Dataset file for ultralytics. Paths are relative to the repo root. |
| `splits/gtsdb_{train,val}.txt` | M2-01 | Image names in each split, so everyone uses the same split. |
| `train.py` | M2-02 | Trains a small YOLO model on GTSDB, copies the best weights to `weights/best.pt`, writes val metrics to `report/results/detector.csv`. |
| `infer.py` | M2-03 | `detect(frame)`: YOLO boxes with score >= 0.40 as `Box` objects, best first. |
| `pipeline.py` | M2-03 | `run_pipeline(frame)`: detect, crop with 10% margin, classify, keep confidence >= 0.50. Also a check command for one image. |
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
- **Kaggle copy bug, fixed by the script:** the Kaggle `Test` labels do not use GTSRB ids but the class's position in the alphabetically sorted names "0", "1", "10", ..., "9" (Test "34" is speed limit 70 = GTSRB 4, "28" is turn left ahead = 34, "5" is yield = 13; checked by eye on crops). The `Train` labels are correct. `boxes_gtsrb.csv` gets the corrected ids. The detector itself is not affected, since it has one class.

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
python -m detector.train --plot-only detector/runs/<name>/results.csv         # redraw the curves figure
```

Defaults: `yolo11n.pt` (COCO-pretrained), `--imgsz 960`, `--epochs 50`, early stopping after 15 epochs without improvement, batch 16 on a GPU and 8 on a CPU, seed 42, deterministic. Each run goes to `detector/runs/<name>/` (not committed). After training, the best weights are copied to `detector/weights/best.pt`, the run is evaluated on the val split, and precision, recall, mAP50 and mAP50-95 are appended to `report/results/detector.csv`. The curves go to `report/figures/m2_train_curves.png`.

No NVIDIA GPU: open `detector/train_colab.ipynb` in Colab (instructions inside), then download `best.pt` into `detector/weights/` and run `--eval-only` locally to write the CSV.

Assumptions: the "validation set" is the GTSDB val split above, which is also used to pick the best epoch, so the numbers are slightly optimistic. Precision and recall are at the confidence with the best F1 (ultralytics default); mAP50 is at IoU 0.5.

### Results (GTSDB val)

Trained on a Colab Tesla T4: 15.6 minutes, batch 16, AdamW (picked by ultralytics), 4.3 ms inference per image on the T4. Full numbers in `report/results/detector.csv`, curves in `report/figures/m2_train_curves.png`. ultralytics' own plots (precision-recall curve, confusion matrix) are SVG files in the run folder `detector/runs/yolo11n_960/`, which is on the shared Drive with the weights.


| Run | Model | imgsz | Epochs | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|---|
| `yolo11n_960` | YOLO11n (2.6 M parameters, COCO-pretrained) | 960 | 50 | 0.918 | 0.903 | 0.957 | 0.807 |

The detector finds about 90% of the signs, and about 92% of its boxes are real signs. mAP50 passed 0.9 after 4 epochs and levelled off around 0.95 to 0.96 from about epoch 25, so more epochs would add little. Validation loss kept falling until the end, so there is no sign of overfitting.

## Detect and pipeline (M2-03)

```python
from detector.infer import detect          # detect(frame) -> list[Box]
from detector.pipeline import run_pipeline  # run_pipeline(frame) -> list[Detection]
```

Frames are uint8 RGB arrays (H, W, 3). Both load their weights on the first call and return `[]` when there is no sign.

```
python -m detector.pipeline                                   # GTSDB val image 00785, auto classifier
python -m detector.pipeline --classifier dummy                # with the dummy classifier
python -m detector.pipeline --image <path> --out <png>
```

The check prints each detection with its sign name and saves `report/figures/m2_pipeline_check.png` (red: pipeline output, green: ground truth).

Assumptions:
- ultralytics reads numpy images as BGR, so `detect` flips the RGB frame first.
- Inference runs at the training image size (960). `DETECTOR_WEIGHTS` can point to other weights, e.g. `best_carla.pt`.
- Boxes are clipped to the frame and rounded to whole pixels.
- `run_pipeline` uses `classifier.infer` when `classifier/weights/best.pt` exists, otherwise `common.dummies` (override: `PIPELINE_CLASSIFIER=real|dummy` or `set_classifier()`).
- Crops go to the classifier at full resolution with the 10% margin; the classifier resizes to 64 x 64 itself, after any enhancement (see `common/utils.py`).

## Weights

Not committed. Download `best.pt` and put it in `detector/weights/best.pt`.

- `best.pt` (run `yolo11n_960`, mAP50 0.957 on GTSDB val, 5.5 MB): https://drive.google.com/file/d/1OWtL-6RAf_zCYB21L58x1eE_HiHa_Uet/view?usp=drive_link
- Shared Drive folder `Detector/` (also has `m2_run.zip`, the full run folder with ultralytics' plots): https://drive.google.com/drive/folders/1KQEfQ0OXF5Id-ErJ451UJvRxITddxqTJ?usp=drive_link
