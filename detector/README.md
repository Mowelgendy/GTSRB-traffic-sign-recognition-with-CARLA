# Detector and pipeline (Member 2)

Finds traffic signs in a full RGB frame (`detect`), then crops and names each one with the classifier (`run_pipeline`).

> **Final models of the project: detector `best_carla_r1.pt` (M2-07), classifier `best_carla_v2.pt` (M1-08).** The sections are in the order of the work. In M2-04 to M2-08, "final detector" means `best_n1280.pt` and "final classifier" means `best_carla.pt`, the best models at that time.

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
| `track.py` | M2-08 | `Tracker`: follows signs over frames, votes their class over the last N frames, announces each sign once. `--demo` for a scripted example. |
| `test_track.py` | M2-08 | Unit tests for the tracker (flicker, missed frame, two signs, stacked signs, class flip). |
| `track_eval.py` | M2-08 | Simulated drives with real classifier outputs on CARLA crops: chooses the window N and answers the threshold question. |
| `finetune_carla.py`, `carla_eval.py` | M2-07 | Round 1: fine-tuning on CARLA and its evaluation on CARLA val and GTSDB val. |
| `finetune_carla_colab.ipynb` | M2-07 | Runs round 1 on Colab. |
| `prepare_round2.py`, `round2_untyped_review.csv` | M2-12 | Round 2 labels with typed signs only, and the verdict by eye for every untyped plate. |
| `finetune_round2.py`, `round2_eval.py` | M2-12 | Round 2 training, and round 1 against round 2 on the acceptance rule. |
| `speed.py` | M2-09 | Speed of the final pipeline with the tracker: detect, crop, classify, track. |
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

## Tracker and voting across frames (M2-08)

```
python -m detector.track --demo                                        # scripted drive, prints announcements
python -m detector.test_track                                          # 12 unit tests
python -m detector.track_eval --carla data/carla_full/carla_full       # simulated drives (about a minute)
```

`Tracker` turns the per-frame output of `run_pipeline` into stable signs.
1. **Matching.** A detection joins a track by IoU >= 0.3. The track's box is first moved on at its last speed, so a fast sign or one missed for a frame still overlaps; the nearest centre is a fallback for small boxes. A track survives 5 frames without a detection.
2. **Voting.** The class is voted by summing the classifier confidences per class over the last **N = 11** frames.
3. **Announcing.** A sign is announced once, after 3 frames. A later change of the voted class is logged, and re-announced only if the new class has at least twice the votes of the old one.

It uses only `(class_id, confidence)` from `classify`; `common/` and `carla_sim/` are not changed.

### Use in `live_demo.py` (for Member 3)

```python
from detector.pipeline import run_pipeline
from detector.track import Tracker

tracker = Tracker()                          # iou 0.3, max_missed 5, window 11, min_hits 3, switch_ratio 2.0
# optional: Tracker(class_names={id: name}) gives readable log lines

for frame in camera_frames:                  # uint8 RGB (H, W, 3)
    out = tracker.update(run_pipeline(frame))
    for a in out.announcements:              # once per sign; a.kind is "new" or "changed"
        print(a.message)                     # e.g. "frame 42: track 3: 14 Stop (vote share 1.00)"
    for t in out.tracks:                     # draw these instead of the raw detections
        if t.missed == 0 and t.announced_class is not None:
            draw_box(frame, t.box, t.class_id, t.vote_share)
```

Call `tracker.reset()` when the car is moved to a new place (a new episode). `tracker.log` keeps every announcement, class change and lost track. Time per frame: **18 µs median, 117 µs at the 99th percentile** (73,548 simulated frames on the i7-1355U), against about 230 ms for `run_pipeline`.

### Simulated drives (`track_eval.py`)

Each simulated sign comes 1 m closer per frame, from about 30 m to 6 m. In each frame:
- the detector misses it with probability 0.10;
- otherwise the output is the **real classifier output on a real CARLA crop** of that class, taken among the 5 crops closest to the current distance;
- outputs below the classification threshold are dropped, as `run_pipeline` drops them.

Boxes come from a pinhole camera (1280 x 720, 90 degrees), so they grow and move outward. 30% of the drives have two signs. There are 500 drives per setting, with seed 42. Results: `report/results/m2_tracker.csv`, `m2_tracker_speed.csv`. Figure: `report/figures/m2_tracker.png`.

**Which data chooses the settings.** The 274 CARLA test crops were not used to choose anything. The final classifier (`best_carla.pt`) is almost perfect on the train and val crops (it was fine-tuned on train and its epoch picked on val; 99.6% on val), so with it every N gives the same result. The settings were therefore chosen with the **GTSRB-only classifier (`best_gtsrb.pt`) on the 1,317 train+val crops**. These are real outputs on real CARLA crops, but noisy (52% per crop), which is the case voting is for.

**Key finding: the classifier is well calibrated.** In both classifiers, wrong answers have a confidence below 0.50: on train+val with `best_gtsrb.pt`, all 547 crops it scores at or above 0.50 are right. So **at the current threshold 0.50, every output is right and voting has nothing to correct.** Errors only make a sign stay silent: about a quarter of the signs are never announced, the US rectangular speed limits that `best_gtsrb.pt` cannot read. Voting matters only below 0.50, where wrong classes pass. The case from the issue shows this: on the 71 US speed limit 50 test crops, the final classifier is 70% right, but only 4 reach 0.50 and most are between 0.30 and 0.50.

**Window N** (train+val, `best_gtsrb.pt`; ~660 signs; at 0.40 and 0.50 every N gives the same result):

| Threshold | N | Single-frame acc. | Voted acc. | Signs announced | Right first time | Wrong announcements | Frames to announce |
|---|---|---|---|---|---|---|---|
| 0.30 | 1 | 0.982 | 0.982 | 75.8% | 73.4% | 16 | 3.42 |
| 0.30 | 3 | 0.982 | 0.984 | 75.8% | 73.8% | 13 | 3.42 |
| 0.30 | 5 | 0.982 | 0.985 | 75.8% | 74.9% | 7 | 3.42 |
| 0.30 | 7 | 0.982 | 0.985 | 75.8% | 75.3% | 5 | 3.42 |
| 0.30 | **11** | 0.982 | **0.986** | 75.8% | **75.3%** | **3** | 3.42 |
| 0.40 | 1 / 3 | 0.998 | 0.998 | 75.7% | 75.5% | 1 | 3.42 |
| 0.40 | 5 to 11 | 0.998 | 0.999 | 75.7% | 75.7% | 0 | 3.42 |
| 0.50 | any | 1.000 | 1.000 | 74.2% | 74.2% | 0 | 3.62 |

At 0.30, voting over 11 frames cuts wrong announcements from 16 to 3 and raises voted accuracy above single-frame accuracy. **N = 11** was chosen by the rule fixed before the test run: fewest wrong announcements at the lowest threshold, then most right first announcements, then fastest. N = 7 to 11 are within noise of each other (5 against 3 wrong). Duplicate announcements are 14 to 25 per ~660 signs (2 to 4%). They are the same sign announced again, with the same class, after it was dropped for more than 5 frames in a row.

**Threshold question: with voting, can the classification threshold go below 0.50?**
- **0.40 yes, on train+val.** With N >= 5 there are no wrong announcements (the same as 0.50), 1.5 points more signs are announced (75.7% against 74.2%), and they are announced 0.2 frames sooner.
- **0.30 no.** Voting keeps wrong announcements low on train+val (3), but the test report below shows it does not hold for a class the tuning crops do not contain.

**Test split, reported once with the final classifier** (274 crops; classes stop, yield, speed limit 30 and US speed limit 50; not used for any choice):

| Threshold | N | Single-frame acc. | Voted acc. | Signs announced | Right first time | Wrong announcements | Frames to announce |
|---|---|---|---|---|---|---|---|
| 0.30 | 1 | 0.942 | 0.942 | 100% | 87.0% | 85 | 2.86 |
| 0.30 | 11 | 0.942 | 0.961 | 100% | 89.6% | 78 | 2.86 |
| 0.40 | 1 | 0.995 | 0.995 | 82.8% | 82.8% | 0 | 3.44 |
| 0.40 | 11 | 0.995 | 0.995 | 82.8% | 81.9% | 6 | 3.44 |
| 0.50 | 1 / 11 | 1.000 | 1.000 | 75.7% | 75.7% | 0 | 2.56 |

The wrong announcements on test come from the US speed limit 50 crops. It is the only test class below 98% per crop, and train+val have no speed limit 50 at all. At 0.30, its 30% wrong frames pass and voting only trims them (85 → 78). At 0.40, 7 points more signs are announced than at 0.50 (82.8% against 75.7%), but N = 11 gives 6 wrong announcements where N = 1 gives none: wrong votes that stay in a long window can cause a late "changed" announcement.

**Recommendation for Member 1 (`common/` is not changed here):**
- **Keep `CLASSIFICATION_THRESHOLD = 0.50` for now.** With a calibrated classifier, the tracker's main gains at 0.50 are announcing each sign once and bridging missed frames, not correcting classes.
- **0.40 is the candidate if more signs should be announced.** It had no wrong announcements on train+val and announces 7 points more signs on test. It needs the end-to-end CARLA test with real drives (M3-09) before switching, because the one class that is missing from train+val produced its only wrong announcements.
- **Do not go to 0.30.** Wrong classes of unfamiliar signs pass in large numbers, and voting cannot remove them.

## Round 1: fine-tuning on CARLA (M2-07)

**Why.** M3-07 showed that the detector finds 0 of the 68 rectangular (US-style) speed limits on CARLA val, and only 0.646 of all signs at the 0.10 threshold. The classifier is not the problem (it reads 0.946 to 0.993 of the boxes it is given), so the detector gets the first round of CARLA data.

**What was run** (`finetune_carla.py`, the same recipe for both runs: start from `best_n1280.pt`, 40 epochs, 1280 px, seed 42, strong augmentation as in M2-04, optimizer auto):

| Run | Training data | Notes |
|---|---|---|
| `r1_carla` | `carla_full` train only (1,500 frames, Town04 to Town07) | CARLA only |
| `r1_mixed` | `carla_full` train + GTSDB train (600 images) | CARLA and real photos together |

CARLA val (300 frames) chose the best epoch and the winner. CARLA test (Town15) was not opened. Both runs were trained on a laptop RTX 3050 with 4 GB, so the batch size is 4 instead of 16 (about 1 hour per run). Ultralytics accumulates gradients to a nominal batch of 64 (`nbs=64`), so the update size is the same as with batch 16; the normalization statistics are a little noisier.

**Results** (`carla_eval.py`, detection threshold 0.10, IoU 0.5; files `m2_carla_round1*.csv`):

| | baseline (`best_n1280.pt`) | `r1_carla` | `r1_mixed` |
|---|---|---|---|
| CARLA val recall | 0.646 | 0.986 | **0.993** |
| CARLA val precision | 0.852 | 0.906 | 0.893 |
| Rectangular speed limits found | 0 / 68 | 68 / 68 | **68 / 68** |
| Speed limit 40, 90 and untyped plates ("unknown" shape) | 0.263 | 1.000 | 0.974 |
| GTSDB val recall | 0.945 | **0.490** | **0.956** |
| GTSDB val precision | 0.939 | 0.656 | 0.910 |

- **`r1_carla` forgets real photos.** GTSDB recall falls from 0.945 to 0.490, far more than the 0.02 allowed by the issue, so it is rejected.
- **`r1_mixed` is chosen.** It keeps GTSDB (0.956 against 0.945) and learns CARLA, including all 68 rectangles. Recall is above 0.97 in every weather and at every distance in the table `m2_carla_round1_breakdown.csv`.
- **A cost.** GTSDB precision at 0.10 goes from 0.939 to 0.910, so there are some more false boxes. The classifier's 0.50 threshold should reject most of them; the end-to-end rerun (M3-08) will show it.
- **Speed.** The architecture is the same (YOLO11n at 1280 px), so the speed guard from M2-07 is not affected. The detect times in `m2_carla_round1_speed.csv` were measured on the 4 GB laptop GPU with the first model including warm-up, so they are not comparable with the 21.8 ms measured in M3-07.

**Caveat: CARLA val is not a blind test.** The best epoch was picked on it, and its Town04, Town05 and Town07 frames come from the same towns as train (other seeds). The CARLA numbers above are therefore optimistic. The blind checks are the Town15 test (M3-08) and the towns that never appear in training in `carla_extra` (Town03 has rectangles; Town01 has round signs only).

**Weights:** `r1_mixed` is `Detector/best_carla_r1.pt` on the Drive. Round 2 (M2-12, next section) did not pass its acceptance rule, so this is the **final detector**. `r1_carla` is kept as `Detector/best_carla_only_r1.pt` for the record. Not committed.

## Round 2: far signs (M2-12)

**Result: not accepted. Round 1 (`best_carla_r1.pt`) stays the final detector.** Round 2 is better on most measures, but it finds 31 of 37 far rectangles and the rule, committed before the training, asks for 34.

**Why.** M3-08 showed that round 1 misses typed signs 20 to 30 m away in towns it never saw: 8 of 37 rectangular speed limit 30 signs (Town03) and 6 round speed limit 90 signs (Town02).

```
python -m detector.prepare_round2                 # new labels in data/carla_round2, typed signs only
python -m detector.finetune_round2                # GPU, 94 minutes on an RTX 3050 laptop
python -m detector.round2_eval                    # round 1 against round 2
```

`round2_eval` needs the classifier of the rule, `best_carla.pt` (md5 `52956d1dd301c16476a051d5d22d4479`). If `classifier/weights/best.pt` is already `best_carla_v2.pt`, give the old file with `--classifier`.

**Training.** The recipe of `r1_mixed` (start from `best_n1280.pt`, 40 epochs, 1280 px, batch 4, seed 42, strong augmentation), with 1,200 `extra_train` frames added: 3,300 images in total. Trained on Member 1's laptop. The best epoch was 38, chosen on `carla_full` val and `extra_val` together. `extra_val` was never trained on.

**Untyped plates.** Members 1 and 2 agreed that the detector should not learn plates without a CARLA type (one-way arrows, direction boards, backs of signs), because they have no GTSRB class. Every such box was checked by eye (`round2_untyped_review.csv`). 143 were removed from `carla_full` train and 107 from `extra_train`; none was a real yield sign. In `extra_val`, 17 of 133 are real yield signs. In the evaluation, untyped plates are neutral: a detection on one is neither a hit nor a false alarm. The original datasets are unchanged.

**The rule** (`report/m2_round2_acceptance_rule.md`, commit `af335f7`, before the training) and the outcome (`report/results/m2_carla_round2.csv`):

| Condition | Round 1 | Round 2 | Needed | Passed |
|---|---|---|---|---|
| `extra_val`, typed signs of 16 px or more | 418 / 432 (0.968) | 426 / 432 (0.986) | above round 1 | yes |
| `extra_val`, rectangles of 16 px or more | 29 / 37 (0.784) | 31 / 37 (0.838) | 34 (0.90) | **no** |
| `extra_val`, typed signs of 16 px or more at 20 to 30 m | 132 / 146 (0.904) | 140 / 146 (0.959) | above round 1 | yes |
| `carla_full` val, typed signs | 281 / 282 (0.996) | 281 / 282 (0.996) | at most 0.01 lower | yes |
| GTSDB val, all signs | 345 / 361 (0.956) | 341 / 361 (0.945) | at most 0.02 lower | yes |
| `extra_val`, false alarms per image | 31 / 600 (0.052) | 34 / 600 (0.057) | at most 0.02 higher | yes |

- **Fixed:** all 6 missed round speed limit 90 signs. Every round sign and stop sign of 16 px or more in `extra_val` is now found.
- **Not fixed:** 6 of the 8 missed rectangles.
- **GTSDB:** 4 fewer signs found, but also fewer false boxes (34 to 24 on 300 images).

**Known limitation: far rectangles.** Rectangular (US-style) speed limits that are 16 to 20 px wide, 22 to 27 m away, are still missed in Town03. The other distances are fine: every typed sign closer than 20 m is found by both rounds. In a drive, such a sign is seen again as the car gets closer. The 37 rectangles come from only 5 physical signs in one town, so 0.784 and 0.838 are rough numbers.

**False alarms, checked by eye.** Counted as in M3-08 (untyped plates included) they go from 35 to 44: 13 are new and 4 are gone.

| What it is | Round 1 | Round 2 | Real mistake? |
|---|---|---|---|
| Real sign without a label (closer than 5 m or cut by the frame edge), read correctly | 15 | 15 | no |
| Real yield sign without a CARLA type (Town10HD), read correctly | 4 | 10 | no |
| Speed limit 90 read as 30 | 11 | 14 | yes, by the classifier |
| Something else | 5 | 5 | yes |
| **Total** | **35** | **44** | |
| **Real mistakes** | **16** | **19** | |

- **The 13 new ones:** 6 real yield signs that round 1 missed, 4 speed limit 90 signs read as 30, and 3 backs of stop signs in Town10HD (a grey octagon, 15 to 18 px wide) read as "No passing". Round 1 already made this last mistake once, in another frame.
- **The 4 that are gone:** a tree trunk, leaves, a car wheel, and one speed limit 90 read as 30.
- So the rise from 35 to 44 is mostly the detector finding more real signs. Real mistakes go from 16 to 19 (0.027 to 0.032 per image).
- These numbers use the classifier `best_carla.pt`, as the rule says. The final classifier is now `best_carla_v2.pt` (M1-08), which was trained to reject speed limits 40 and 90. Round 2 was not measured with it here.

**`extra_val` is no longer a blind test.** The gaps were found on it and it helped to choose the epoch of round 2, so the round 2 numbers above are slightly optimistic. Town01 (`extra_test`) and Town15 (`carla_full` test) were not opened. They are for M3-12, where round 2 is measured only as a comparison. There is no round 3.

## Final speed of the pipeline (M2-09)

**Result: 16.1 ms per frame, or 62 frames per second,** for the final models with the tracker on an NVIDIA GeForce RTX 3050 Laptop GPU (4 GB). Measured by Member 1, because the GPU is in his laptop.

```
python -m detector.speed --detector detector/weights/best_carla_r1.pt --classifier classifier/weights/best.pt --extra ../datasets/carla_extra/carla_extra
```

The script checks the md5 of both files: the detector must be `best_carla_r1.pt` and the classifier `best_carla_v2.pt`. It stops if the laptop runs on battery.

**How it was measured.** The real `run_pipeline()` and `Tracker.update()`, one frame at a time. 300 frames of 1280 x 720 from the 15 drives of `extra_val`, passed 3 times (900 measurements), detector at 1280 px, thresholds 0.10 and 0.50, enhancement off. The first 50 frames were a warm-up and are not counted. Files: `report/results/m2_speed.csv` (summary), `m2_speed_frames.csv` (every frame), `report/figures/m2_speed.png`.

| Stage | Mean (ms) | Median (ms) | 95% of frames under (ms) |
|---|---|---|---|
| Detect (YOLO11n) | 14.93 | 14.73 | 16.41 |
| Classify (SmallCNN, all crops in one batch) | 1.09 | 1.18 | 2.18 |
| Cutting crops | 0.01 | 0.01 | 0.02 |
| Track | 0.04 | 0.04 | 0.05 |
| **Total** | **16.06** | **16.04** | **18.06** |

- **The detector takes 93% of the time.** The classifier and the tracker cost almost nothing.
- **More signs cost little:** 14.4 ms for a frame without a detected sign, 16.6 ms with one, 17.0 ms with two or more.
- **Stable:** the three passes gave 16.0, 16.1 and 16.2 ms. All 900 measurements were under 50 ms, the time of one frame at 20 FPS.

**What this number does not include:** reading images from disk, the CARLA simulator, drawing and writing the video. The live demo is therefore slower than 62 FPS. Speeds from other machines or earlier issues (M3-07, M2-07) were measured in another way and should not be compared with it.

## Weights

Not committed. Download the file and save it as `detector/weights/best.pt` (that is the name `detect()` loads).

| File in `Detector/` on the Drive | What it is | md5 |
|---|---|---|
| **`best_carla_r1.pt`** | **Final detector** (M2-07, `r1_mixed`): YOLO11n at 1280 px, CARLA and GTSDB | `2e3609a303cd8010901f325a0d818cc9` |
| [`best_carla_r2.pt`](https://drive.google.com/file/d/1hgWPaBYfQ9EBiI5uXhVd-Tzg4CF5deDt/view?usp=drive_link) | Round 2 (M2-12). **For comparison, not final.** | `2d7ea7b8acbb53cebb5f6faf61d0d61a` |
| [`best_n1280.pt`](https://drive.google.com/file/d/1bZlh6mHKKEbvy3IZxlXcZVs-D3odIFdk/view?usp=drive_link) | M2-04, GTSDB only. Start weights of both CARLA rounds | `747c6d7075fd54bee6b5d65d070c4dbd` |
| `best_carla_only_r1.pt` | M2-07, CARLA only. Rejected, kept for the record | |
| [`best.pt`](https://drive.google.com/file/d/1OWtL-6RAf_zCYB21L58x1eE_HiHa_Uet/view?usp=drive_link) | M2-02, first baseline at 960 px. **Not the current detector**, although it has the name that `detect()` loads | |

[Shared Drive folder](https://drive.google.com/drive/folders/1KQEfQ0OXF5Id-ErJ451UJvRxITddxqTJ?usp=drive_link), with `m2_run.zip` and `m2_experiments.zip` (run folders and curves) in `Detector/`. Check which detector you have with `Get-FileHash detector\weights\best.pt -Algorithm MD5`.
