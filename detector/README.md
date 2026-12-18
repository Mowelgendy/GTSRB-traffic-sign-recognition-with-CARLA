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
| `experiments.py` | M2-04 | Six detector runs (image size, model size, augmentation), one table and one figure. Resumable. |
| `experiments_colab.ipynb` | M2-04 | Runs `experiments.py` on Colab and keeps the results on Google Drive. |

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

## Experiments (M2-04)

```
python -m detector.experiments              # all 6 runs on a GPU (about 2.5 h on a Colab T4)
python -m detector.experiments --smoke      # 1 epoch on 10% of the data, checks the flow
python -m detector.experiments --report-only
```

Same seed (42), same 50 epochs (no early stopping), same split and COCO-pretrained start for every run. Table: `report/results/detector_experiments.csv`. Figure: `report/figures/m2_detector_experiments.png`.

| Setting | Model | imgsz | Augmentation | Precision | Recall | mAP50 | mAP50-95 | Train min (T4) | CPU ms / image |
|---|---|---|---|---|---|---|---|---|---|
| `n640` | YOLO11n | 640 | baseline | 0.895 | 0.854 | 0.921 | 0.730 | 12.8 | 65 |
| `n960` | YOLO11n | 960 | baseline | 0.951 | 0.878 | 0.957 | 0.814 | 18.3 | 140 |
| `n1280` | YOLO11n | 1280 | baseline | 0.921 | 0.909 | 0.956 | 0.824 | 27.5 | 288 |
| `s1280` | YOLO11s | 1280 | baseline | 0.940 | 0.911 | 0.960 | 0.833 | 34.6 | 719 |
| `n1280_nomosaic` | YOLO11n | 1280 | mosaic off | 0.918 | **0.939** | 0.972 | 0.827 | 24.9 | 244 |
| **`n1280_strongaug`** | YOLO11n | 1280 | scale 0.9, HSV 0.03 / 0.9 / 0.6 | **0.956** | 0.933 | **0.975** | **0.845** | 27.1 | 235 |

All numbers are on GTSDB val, which ultralytics also uses to pick the best epoch, so they are slightly optimistic. CPU time is the median of 30 single images (batch 1) on the Colab CPU (2 threads); a laptop CPU is faster but ranks the runs the same.

**How much is noise.** `n960` here and the M2-02 baseline (`yolo11n_960`) have the same settings, yet recall is 0.878 against 0.903 (M2-02 cached images in RAM, which ultralytics warns is not deterministic). So differences in recall below about 0.02 to 0.03 (7 to 10 of 361 signs) should not be read as real. The CPU times of the three YOLO11n runs at 1280 (235 to 288 ms) differ for the same reason: same network, noisy shared CPU.

**What matters**
- **Image size matters most.** Recall rises from 0.854 (640) to 0.878 (960) to 0.909 (1280), and mAP50-95 from 0.730 to 0.824. GTSDB signs are small (median 38 px in a 1360 px frame) and shrink further at 640. The cost: CPU time roughly doubles with each step.
- **A bigger model does not pay off.** YOLO11s at 1280 gains 0.002 recall and 0.009 mAP50-95 over YOLO11n, within the noise, and is about 2.5 times slower on the CPU (719 against 288 ms).
- **Augmentation helps at 1280.** Turning mosaic off and stronger scale and colour augmentation both raise recall to about 0.93 to 0.94 and mAP50 to about 0.97.

**Final choice: `n1280_strongaug` (YOLO11n, 1280 px, stronger scale and HSV augmentation).**
Recall comes first, because the classifier can reject a false box but a missed sign is lost. Its recall (0.933) is tied with the no-mosaic run (0.939; the gap is 2 signs, well inside the noise) and clearly above the baseline sizes. On everything else it is the best run: highest precision (0.956), mAP50 (0.975) and mAP50-95 (0.845). The stronger brightness, saturation and scale changes should also help most on CARLA, whose lighting and rendering differ from GTSDB. It keeps the small, fast network: about 4 frames per second on a 2-thread CPU and well over real time on any GPU. If a CPU-only live demo is too slow, run it with `n960` weights as a fallback and say so in the report.

`detect()` reads the image size from the weights, so it runs the new model at 1280 without code changes.

## Weights

Not committed. Download the file and save it as `detector/weights/best.pt` (that is the name `detect()` loads).

- **Current detector: `best_n1280.pt` on the Drive** (run `n1280_strongaug` from M2-04, YOLO11n at 1280, recall 0.933 and mAP50 0.975 on GTSDB val): https://drive.google.com/file/d/1bZlh6mHKKEbvy3IZxlXcZVs-D3odIFdk/view?usp=drive_link
- Previous baseline: `best.pt` on the Drive (run `yolo11n_960` from M2-02, mAP50 0.957). Kept for comparison: https://drive.google.com/file/d/1OWtL-6RAf_zCYB21L58x1eE_HiHa_Uet/view?usp=drive_link
- Shared Drive folder `Detector/` (also has `m2_run.zip` and `m2_experiments.zip` with the run folders, curves and each run's weights): https://drive.google.com/drive/folders/1KQEfQ0OXF5Id-ErJ451UJvRxITddxqTJ?usp=drive_link

Note: on the Drive the new file is called `best_n1280.pt` and the old one is still `best.pt`, because files in the shared folder cannot be renamed from a member's account. Always use the link above for the current model.
