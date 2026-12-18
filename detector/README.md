# Detector and pipeline (Member 2)

Finds traffic signs in a full RGB frame (`detect`), then crops and names each one with the classifier (`run_pipeline`).

## Files

| File | Issue | What it does |
|---|---|---|
| `prepare_gtsdb.py` | M2-01 | Converts GTSDB to YOLO format with one class `sign`, writes `data_gtsdb.yaml`, the split lists and a check figure. |
| `data_gtsdb.yaml` | M2-01 | Dataset file for ultralytics. Paths are relative to the repo root. |
| `splits/gtsdb_{train,val}.txt` | M2-01 | Image names in each split, so everyone uses the same split. |
| `train.py` | M2-02 | Trains a small YOLO model on GTSDB, copies the best weights to `weights/best.pt`, writes val metrics to `report/results/detector.csv`. |
| `infer.py` | M2-03 | `detect(frame)`: YOLO boxes with score >= `DETECTION_THRESHOLD` (0.10 since M2-06) as `Box` objects, best first. |
| `pipeline.py` | M2-03 | `run_pipeline(frame)`: detect, crop with 10% margin, classify, keep confidence >= 0.50. Also a check command for one image. |
| `train_colab.ipynb` | M2-02 | The same training on a free Colab GPU, for machines without an NVIDIA GPU. |
| `experiments.py` | M2-04 | Six detector runs (image size, model size, augmentation), one table and one figure. Resumable. |
| `evaluate.py` | M2-05 | PR curve and confusion at the threshold, recall by box size and sign class, threshold sweep, 12 failure cases, CARLA zero-shot. |
| `pipeline_eval.py` | M2-06 | End-to-end evaluation of detect, crop, classify on GTSDB: where signs are lost, threshold sweep, unknown signs, two classifiers, speed. |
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

## Evaluation (M2-05)

```
python -m detector.evaluate --weights detector/weights/best.pt    # a few minutes on a CPU
python -m detector.evaluate --reuse                               # redraw from saved predictions
```

Final detector (`n1280_strongaug`) on GTSDB val (300 images, 361 signs), boxes matched at IoU >= 0.5, classes from the corrected ids in `boxes_gtsrb.csv`. Results: `report/results/detector_eval*.csv`. Figures: `report/figures/m2_eval_pr_curve.png`, `m2_eval_recall_size_class.png`, `m2_eval_failures.png`.

**At the shared threshold 0.40:** TP 266, FP 2, FN 95, so precision 0.993 and recall 0.737. AP50 = 0.973 (own 101-point computation; ultralytics gives 0.975).

**The threshold is the main problem, not the detector.** 92 of the 95 missed signs were found, only with a score below 0.40. This model gives lower scores than the M2-02 baseline (the median score of a correct box is 0.59), so 0.40 throws most of its recall away:

| Threshold | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| 0.05 | 344 | 34 | 17 | 0.910 | 0.953 | 0.931 |
| **0.10** | 341 | 22 | 20 | 0.939 | **0.945** | **0.942** |
| 0.15 | 331 | 16 | 30 | 0.954 | 0.917 | 0.935 |
| 0.25 | 315 | 7 | 46 | 0.978 | 0.873 | 0.922 |
| 0.40 (current) | 266 | 2 | 95 | 0.993 | 0.737 | 0.846 |

**Recommendation: lower `DETECTION_THRESHOLD` in `common/interface.py` from 0.40 to 0.10.** It has the best F1 and recall 0.945. Recall matters most, and the classifier's own 0.50 threshold can still reject false boxes. `common/` is shared, so the change is proposed to the team lead instead of made here; the end-to-end evaluation should confirm it.

**Decision (Member 1, after M2-06, agreed by the group):** `DETECTION_THRESHOLD` in `common/interface.py` is now 0.10. `CLASSIFICATION_THRESHOLD` stays 0.50. The tables above that say "0.40" are the measurements before the change.

**Recall by box size and class.** At 0.40, recall is 0.63 for small signs (under 32 px, 72/115), 0.76 for medium (144/189) and 0.88 for large (50/57). By class it is uneven: Yield 0.48 (15/31), Stop 0.60 (6/10), speed limit 120 0.30 (3/10) and 70 0.68 (25/37), but 30, 50 and 60 are at 0.86 to 1.00. Almost all of this goes away at 0.10: small 107/115, medium 182/189, large 52/57, Yield 29/31, Stop 10/10, speed limit 120 10/10, speed limit 70 36/37.

**The 12 failure cases** (`m2_eval_failures.png`; missed signs at 0.40, false boxes by score):

| Case | What it is | Likely cause |
|---|---|---|
| M1 | End of no passing by trucks, 35 px, best score 0.01 | Very dark frame (shadow or underpass); the sign is barely visible even to a person. |
| M2 | Traffic signals, 49 px, 0.10 | Upper sign of a stack, in front of bright, busy foliage; the 50 sign below it was found. |
| M3 | General caution, 44 px, 0.11 | Upper sign of a stack, backlit against a grey sky, low contrast. |
| M4 | Priority road, 49 px, 0.39 | Upper sign of a stack; found at 0.39, just under the threshold. |
| M5 | Speed limit 120, 46 px, 0.13 | Upper sign of a stack, backlit; speed limit 120 is rare in the training set. |
| M6 | No passing for trucks, 28 px, 0.33 | Small and dark against a dark background. |
| F1 | Score 0.44 | A real blue round sign at the edge of the frame, cut off; not one of the 43 labelled classes. |
| F2 | Score 0.41 | A yellow direction sign: sign-like, not one of the 43 classes. |
| F3 | Score 0.36 | Sun glare: a bright round blob in a tree. A true false alarm. |
| F4 | Score 0.35 | A blue square sign (pedestrian area or parking): a real sign, not in the 43 classes. |
| F5 | Score 0.34 | A red and white curve chevron: sign-like, not in the 43 classes. |
| F6 | Score 0.32 | A "no stopping" sign (red cross on blue): a real sign, not in the 43 classes. |

**Where the final detector fails (summary)**
1. Most misses are confident enough to find but score below 0.40: 92 of 95 missed signs have a box with IoU >= 0.5 and a lower score.
2. Lowering the threshold to 0.10 raises recall from 0.737 to 0.945 and lowers precision only from 0.993 to 0.939.
3. Small signs are the hardest: recall 0.63 under 32 px against 0.88 over 64 px at 0.40, and 0.93 against 0.91 at 0.10.
4. The upper sign of a stacked pair is missed more often (4 of the 6 sampled misses); the lower sign is usually found.
5. Low contrast hurts: dark frames, backlit signs and bright foliage behind the sign.
6. Yield, Stop and speed limit 120 have the lowest recall at 0.40 (0.48, 0.60, 0.30); at 0.10 they reach 0.94, 1.00, 1.00.
7. Five of the six top false boxes are real traffic signs outside the 43 GTSRB classes (blue signs, chevrons, no stopping); only one (sun glare) has no sign at all.
8. So false boxes reach the classifier as real but unknown signs, and its 0.50 confidence threshold has to reject them; the end-to-end evaluation must check how often it does not.

**CARLA sample, zero-shot (the "before" for M2-07).** Same weights, never trained on CARLA, ultralytics validation (precision and recall at the confidence with the best F1, not at 0.40):

| Split | Precision | Recall | mAP50 | mAP50-95 | Reference in issue M2-05 |
|---|---|---|---|---|---|
| CARLA train (120 frames, 113 signs) | 0.975 | 0.823 | 0.847 | 0.625 | mAP50 0.862, recall 0.823 |
| CARLA val (40 frames, 39 signs) | 0.991 | 0.744 | 0.775 | 0.528 | mAP50 0.798, recall 0.716 |

The reference numbers were measured earlier, most likely with the 960 baseline. The final detector is within 0.02 mAP50 of them, with recall the same or higher. It is already precise on CARLA (0.98 to 0.99) but misses about a quarter of the signs on CARLA val, against 6% on GTSDB at 0.10. That gap is what fine-tuning on CARLA (M2-07) should close. The CARLA test split was not used.

## End-to-end pipeline evaluation (M2-06)

```
python -m detector.pipeline_eval                    # a few minutes on a CPU
python -m detector.pipeline_eval --det-thresholds 0.10 0.15 0.25 0.40 --cls-thresholds 0.35 0.50 0.65
python -m detector.pipeline_eval --reuse            # reuse saved detections and classifications
```

The whole pipeline, as `run_pipeline` runs it (same box conversion, `crop_with_margin` and `classify_batch`), on the GTSDB val images that contain signs: 235 images, 360 signs with a known class (the box with the broken label is left out). A sign counts as **correct** if a kept box matches it (IoU >= 0.5) and the classifier names the right class with confidence at or above its threshold. A **false alarm** is any pipeline output that is not a correct sign: a box on no sign, or a wrong class. The thresholds are arguments of the script; `common/interface.py` was not changed. Results: `report/results/m2_pipeline_eval*.csv`. Figures: `report/figures/m2_pipeline_eval.png`, `m2_pipeline_eval_falseboxes.png`.

**Classifier weights used** (from the shared Drive folder `Classifier/`, downloaded on 18 December 2026):

| Local file | Drive file | Size |
|---|---|---|
| `classifier/weights/best.pt` | `best_carla.pt` (run `ft_carla_cure_synth`, final classifier) | 3,308,629 bytes |
| `classifier/weights/best_gtsrb.pt` | `best.pt` (run `opt_adam`, GTSRB only) | 3,308,309 bytes |

**Main table: current defaults (detection 0.40, classification 0.50), final classifier**

| Group | Signs | Correct | End-to-end | Missed by detector | Rejected by classifier | Wrong class |
|---|---|---|---|---|---|---|
| Stop | 10 | 6 | 0.600 | 4 | 0 | 0 |
| Yield | 31 | 15 | 0.484 | 16 | 0 | 0 |
| Speed limit 30 | 31 | 28 | 0.903 | 3 | 0 | 0 |
| Speed limit 50 | 22 | 19 | 0.864 | 3 | 0 | 0 |
| Speed limit 60 | 10 | 9 | 0.900 | 0 | 0 | 1 |
| Speed limit 70 | 37 | 25 | 0.676 | 12 | 0 | 0 |
| Speed limit 80 | 16 | 13 | 0.812 | 3 | 0 | 0 |
| Speed limit 100 | 3 | 2 | 0.667 | 1 | 0 | 0 |
| Speed limit 120 | 10 | 3 | 0.300 | 7 | 0 | 0 |
| All other classes | 190 | 141 | 0.742 | 46 | 3 | 0 |
| **All signs** | **360** | **261** | **0.725** | **95** | **3** | **1** |

At the defaults, 95 of the 99 lost signs are lost at the detector and only 4 at the classifier. The classifier is not the bottleneck on GTSDB.

**Threshold sweep, final classifier** (end-to-end rate / false alarms per image; 235 images):

| Detection \ classification | 0.35 | 0.50 | 0.65 |
|---|---|---|---|
| 0.10 | 0.936 / 0.026 | **0.931 / 0.013** | 0.922 / 0.013 |
| 0.15 | 0.908 / 0.021 | 0.903 / 0.013 | 0.894 / 0.013 |
| 0.25 | 0.864 / 0.017 | 0.858 / 0.013 | 0.853 / 0.013 |
| 0.40 | 0.728 / 0.013 | 0.725 / 0.013 | 0.722 / 0.013 |

With classification 0.50, lowering the detection threshold from 0.40 to 0.10 raises the end-to-end rate from 0.725 to **0.931** (335 of 360 signs) and **does not add a single false alarm**: there are 3 in total on 235 images at every detection threshold (1 unknown sign and 2 wrong classes on real signs). With 0.10 / 0.50, Stop, speed limit 30, 100 and 120 are all 100%, Yield 0.935, and all speed limits 0.969.

**Unknown signs (question from Member 1).** These are false boxes: a detection that matches no ground-truth sign. The classifier rejects almost all of them:

| Detection threshold | False boxes | Confidence >= 0.50 | Per image |
|---|---|---|---|
| 0.10 | 19 | 1 | 0.004 |
| 0.15 | 13 | 1 | 0.004 |
| 0.25 | 6 | 1 | 0.004 |
| 0.40 | 2 | 1 | 0.004 |

The same for both classifiers. The only false box that gets through is a yellow direction arrow in 00654, which the classifier calls "Priority road" with 0.68 (the GTSRB priority road sign is a yellow diamond). The other 11 of the 12 most confident false boxes stay below 0.44 (`m2_pipeline_eval_falseboxes.png`). They are:
- real signs outside the 43 classes: blue cycle path, pedestrian crossing, no stopping, chevron, bus stop
- the back of a sign
- sun glare
- a bright patch of sky
- a house gable

**Two classifiers.** On GTSDB, the final classifier (`best_carla.pt`) and the GTSRB-only one (`best_gtsrb.pt`) are within 0.3 points of each other everywhere: 0.931 against 0.928 end-to-end at 0.10 / 0.50, and 0.725 against 0.725 at the defaults. The CARLA fine-tuning did not cost anything on German photos.

**Speed** (`report/results/m2_pipeline_eval_speed.csv`): on the laptop CPU (Intel i7-1355U, 12 threads, no GPU), median per image over 30 images:
- detect: 219 ms
- crop: 0.3 ms
- classify: 9 ms
- **total: 230 ms**, about 4.3 frames per second

The detector at 1280 px is 95% of the time. No GPU was available for a GPU measurement.

**Threshold recommendation (for Member 1 to decide):**
- **`DETECTION_THRESHOLD = 0.10`** (now 0.40): end-to-end rate 0.725 → 0.931 on GTSDB, with the same 0.013 false alarms per image.
- **`CLASSIFICATION_THRESHOLD` stays 0.50.** 0.35 adds only 2 correct signs but doubles the false alarms (3 → 6). 0.65 loses 3 signs and removes no false alarm.
- Caveat: GTSDB val also picked the detector's best epoch, so the detector numbers are slightly optimistic. The CARLA test split should confirm the choice.

## Weights

Not committed. Download the file and save it as `detector/weights/best.pt` (that is the name `detect()` loads).

- **Current detector: `best_n1280.pt` on the Drive** (run `n1280_strongaug` from M2-04, YOLO11n at 1280, recall 0.933 and mAP50 0.975 on GTSDB val): https://drive.google.com/file/d/1bZlh6mHKKEbvy3IZxlXcZVs-D3odIFdk/view?usp=drive_link
- Previous baseline: `best.pt` on the Drive (run `yolo11n_960` from M2-02, mAP50 0.957). Kept for comparison: https://drive.google.com/file/d/1OWtL-6RAf_zCYB21L58x1eE_HiHa_Uet/view?usp=drive_link
- Shared Drive folder `Detector/` (also has `m2_run.zip` and `m2_experiments.zip` with the run folders, curves and each run's weights): https://drive.google.com/drive/folders/1KQEfQ0OXF5Id-ErJ451UJvRxITddxqTJ?usp=drive_link

Note: on the Drive the new file is called `best_n1280.pt` and the old one is still `best.pt`, because files in the shared folder cannot be renamed from a member's account. Always use the link above for the current model.
