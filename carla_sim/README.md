# CARLA simulation (Member 3)

Runs the CARLA simulator for the project: sign inventory, labeled dataset, live test and the sim-to-real experiments.

## Versions

| What | Version |
|---|---|
| CARLA server | 0.9.16 (Windows package) |
| CARLA Python package | 0.9.16 (must equal the server version) |
| Python | 3.12.10 |
| Tested on | Windows 11, NVIDIA RTX 4060 Laptop GPU (8 GB), 32 GB RAM |

CARLA has its own Python environment and its own `requirements.txt`, separate from the root one used by Members 1 and 2.

## Files

| File | What it does |
|---|---|
| `requirements.txt` | Python packages for the CARLA environment. |
| `test_connection.py` | Connects to the server, loads a map, spawns a car, ticks, prints its location and destroys it. |
| `inspect_signs.py` | Counts the traffic signs of every town, checks which ones are visible and photographs them. |
| `sign_inventory.csv` | Result: number of sign actors per map and type. |
| `sign_visibility.csv` | Result: the same, plus the number that have a real sign plate. |
| `collect.py` | Drives a car and saves labeled frames, sign crops and the CSV files. |
| `check_dataset.py` | Checks the dataset and draws the labels on some frames. No server needed. |
| `collect_all.py` | Runs every planned drive of the full dataset (M3-04), one after another. |
| `dataset_report.py` | Tables, figure and marking columns of the dataset report (M3-05). No server needed. |
| `live_demo.py` | Live demo: drives, runs the sign pipeline and the tracker on every frame, shows and records it (M3-06, M3-09). |
| `demo_video.py` | The overlay, captions and end screen of the demo video (M3-09). No server needed. |
| `demo_script.json` | Drives, captions and counts of the demo video (M3-09). |
| `report_figures.py` | Two figures of the report chapter `report/chapters/m3_carla.md`: CARLA signs and a frame of the demo (M3-10). No server needed. |
| `experiments.py` | Real models on the CARLA frames: val sweep, test, speed, false alarms (M3-07). No server needed. |
| `test_with_dummies.py` | Runs the experiment harness with the dummy functions and checks its numbers (M3-07). |
| `probe_signs.py` | Lists the sign-like blueprints of CARLA and tests whether signs can be placed (M3-11). |
| `collect_extra.py` | Runs every planned drive of the supplementary set (M3-11), one after another. |
| `extra_report.py` | Count tables of the supplementary set (M3-11). No server needed. |
| `blind_eval.py` | The pipeline on the blind towns, extra_val (M3-08), and the final models with `--final` (M3-13). No server needed. |
| `blind_review.csv` | What every false alarm of `blind_eval.py` really is, checked by eye (M3-08). |
| `final_test.py` | The final test on Town15 and Town01, once (M3-12). No server needed. |
| `final_test_review.csv` | What every false alarm of the final pipeline really is, checked by eye (M3-12). |

## Install

1. Download the Windows package of CARLA 0.9.16 from https://github.com/carla-simulator/carla/releases/tag/0.9.16 and extract it to `C:\CARLA`, so that `C:\CARLA\CarlaUE4.exe` exists.
2. Install Python 3.12.
3. Create the environment **outside** the repository (PowerShell):

   ```powershell
   mkdir $HOME\CARLA_Project
   py -3.12 -m venv $HOME\CARLA_Project\carla_env
   ```

4. Activate it and install the packages, from the repository root:

   ```powershell
   & "$HOME\CARLA_Project\carla_env\Scripts\Activate.ps1"
   python -m pip install -r carla_sim/requirements.txt
   ```

## Start the server

Double-click `C:\CARLA\CarlaUE4.exe`, or in PowerShell:

```powershell
& "C:\CARLA\CarlaUE4.exe"
```

Wait until the city is visible. The server listens on `localhost:2000`. On a weak GPU, start it in low quality:

```powershell
& "C:\CARLA\CarlaUE4.exe" -quality-level=Low
```

## Test the installation

With the server running and the environment activated, from the repository root:

```powershell
python -m carla_sim.test_connection
```

A Tesla Model 3 is visible in the CARLA window for about 10 seconds, and the last line printed is `TEST PASSED`. Options: `--map`, `--vehicle`, `--ticks`, `--seed`, `--host`, `--port`, `--timeout`.

## Traffic signs and chosen maps

Phase 1 sample: **Town04** and **Town05**. Full dataset (M3-04): Town04, Town05, Town06 and Town07 for train and val, **Town15** for test. Town06, Town07 and Town15 come from CARLA's additional maps (`AdditionalMaps_0.9.16.zip`, extracted into `C:\CARLA`).

List the signs again (about 5 minutes, server running):

```powershell
python -m carla_sim.inspect_signs
```

Many CARLA sign actors are invisible: they mark a place on the road and have no sign plate. Only 8 of the 64 `traffic.stop` actors and 1 of the 5 `traffic.yield` actors have one. The choice of maps therefore uses the **visible** signs (`sign_visibility.csv`), not the number of actors (`sign_inventory.csv`).

Visible signs that overlap GTSRB:

| Map | Speed limit 30 | Speed limit 60 | Stop | Yield | Total |
|---|---|---|---|---|---|
| Town01 | 11 | 5 | 0 | 0 | 16 |
| Town02 | 12 | 7 | 0 | 0 | 19 |
| Town03 | 7 | 2 | 0 | 0 | 9 |
| **Town04** | 19 | 13 | 0 | 0 | **32** |
| **Town05** | 8 | 4 | 5 | 0 | **17** |
| Town10HD | 0 | 0 | 3 | 1 | 4 |

Additional maps (speed limit 50 is GTSRB class 2, found only in Town15):

| Map | Speed limit 30 | Speed limit 50 | Speed limit 60 | Stop | Yield | Total |
|---|---|---|---|---|---|---|
| **Town06** | 16 | 0 | 20 | 0 | 0 | **36** |
| **Town07** | 26 | 0 | 0 | 19 | 20 | **65** |
| Town11 | 9 | 0 | 0 | 0 | 0 | 9 |
| **Town15** | 100 | 10 | 0 | 7 | 55 | **172** |

The inspection script counts 1 visible yield in Town06, but its photo shows a wall: a wrong match. Town12 and Town13 (very large maps) were inspected later, in M3-11 (see the speed limit list there). All speed limits in Town06, Town07, Town11 and Town15 are US rectangles. The yield signs of Town07 and Town15 are red-bordered triangles like the German sign, with a faint word YIELD that is visible only from close by.

Overlapping classes, also filled in `common/class_map.csv`:

| GTSRB id | Name | CARLA type id | Looks like the GTSRB sign? |
|---|---|---|---|
| 1 | Speed limit 30 | `traffic.speed_limit.30` | Yes when round. Some are white US rectangles (see below). |
| 2 | Speed limit 50 | `traffic.speed_limit.50` | No: white US rectangle. Only in Town15 (10 signs). |
| 3 | Speed limit 60 | `traffic.speed_limit.60` | Yes when round. Some are white US rectangles (see below). |
| 13 | Yield | `traffic.yield` | Yes in Town07 and Town15 (triangle with a faint word YIELD). The one sign of Town10HD has a clear word YIELD. |
| 14 | Stop | `traffic.stop` | Yes |

No GTSRB class: `traffic.speed_limit.40`, `traffic.speed_limit.90`, `traffic.unknown`.

Limits found in the photos (up to 8 signs per type and map were checked):

- US rectangles with the text SPEED LIMIT: 5 of the 7 speed limit 30 signs in Town03, and in Town05 2 of the 8 speed limit 30 and 2 of the 4 speed limit 60 signs. They have the same type id as the round ones. In Town04 the 8 + 8 signs checked are all round, but at least one of the other speed limit 60 signs is a rectangle (seen in the collected frames).
- "Visible" means that a traffic-sign box of the map lies within 6 m of the actor. The one visible `traffic.unknown` in Town10HD is a wrong match (5.6 m away).
- Some Town04 signs were placed twice on the same spot (seen for speed limit 90), so the counts can be slightly too high. `collect.py` labels such a pair once.
- Town10HD has 142 more traffic-sign boxes without a sign actor, so CARLA gives no type for them.

## Collect labeled frames

One call is one driving run. Use another seed for every run. A run that stopped early continues with the same command.

```powershell
python -m carla_sim.collect --map Town04 --frames 120 --split train --seed 42
python -m carla_sim.collect --map Town04 --frames 40 --split val --seed 43
python -m carla_sim.collect --map Town05 --frames 40 --split test --seed 44
python -m carla_sim.check_dataset
```

These commands made the phase 1 sample: 200 frames in clear weather, 20 of them without a sign, with 188 sign boxes and 136 crops (63 speed limit 30, 60 speed limit 60, 13 stop). All boxes were also checked by eye.

**Which method worked for the sign boxes:** the first one of the plan. `world.get_level_bbs(carla.CityObjectLabel.TrafficSigns)` works in CARLA 0.9.16 and gives a tight box around the sign plate, without the pole. Each box is matched to the nearest sign actor for its type, projected into the image, and kept only if traffic-sign pixels of the segmentation camera cover at least 30% of it. The connected regions of the segmentation image were not needed.

Choices:

- The car drives on autopilot but is put down before one sign after the other, so that most frames show a sign.
- Speed limits 40 and 90 get a detector label but no crop, because GTSRB has no such class.
- US-style signs keep their class. `crops_extra.csv` gives the shape of every sign, so results can be split into round and rectangle.
- The back of a sign is not labeled.

Limit: a sign is usually narrower than 16 pixels beyond about 30 m, so only 4 of the 136 crops are farther than 30 m. The 30 to 60 m distance bin will stay almost empty with 1280 x 720 frames.

## Full dataset (M3-04)

```powershell
python -m carla_sim.collect_all --dry-run   # the plan: 40 runs, 2,100 frames
python -m carla_sim.collect_all             # about 1 hour; run again to continue after a stop
python -m carla_sim.check_dataset --data data/carla_full
```

Result: **2,100 frames, 2,088 sign boxes, 1,591 crops**, `check_dataset.py`: CHECK PASSED. Output folder `data/carla_full`.

Plan (`collect_all.py` holds every seed):

| Split | Towns | Runs | Frames |
|---|---|---|---|
| train | Town04, Town05, Town06, Town07 | 20 | 1,500 |
| val | Town04, Town05, Town07 (other seeds and routes) | 15 | 300 |
| test | Town15 only, a town never seen in train or val | 5 | 300 |

Every split has **five weather types**: clear, cloudy, rain, dusk (headlights on) and night. Night uses headlights, high beams and camera exposure +4 (setting C, chosen by Member 1 after a check of 16 test crops per setting). Without the brighter exposure, most night crops were black. Frames per split and weather are equal; crops per split and weather lie between 204 and 224 (train), 45 and 54 (val), 54 and 57 (test).

All runs use `--balance` (every sign type and shape gets its own turn) and `--label-untyped`: sign plates without a CARLA type, mostly small arrow plates in Town06, get a detector label but no crop. Speed limits 40 and 90 also get a detector label only. Detector-only boxes: 497 of 2,088.

Crops by split, class and shape:

| Class | Shape | Train | Val | Test |
|---|---|---|---|---|
| 1 Speed limit 30 | round | 128 | 33 | 0 |
| 1 Speed limit 30 | rectangle | 219 | 37 | 52 |
| 2 Speed limit 50 | rectangle | 0 | 0 | 71 |
| 3 Speed limit 60 | round | 185 | 50 | 0 |
| 3 Speed limit 60 | rectangle | 216 | 31 | 0 |
| 13 Yield | triangle | 113 | 40 | 78 |
| 14 Stop | octagon | 209 | 56 | 73 |
| **All** | | **1,070** | **247** | **274** |
| Rectangles together | | **435** | **68** | **123** |

Targets of the issue: rectangular crops at least 100 in train and 30 in val and test (met); stop and yield in train, val and test (met).

Good to know:

- **Class 2 (speed limit 50)** is only in test: 71 crops of about 10 physical signs in Town15. It is a "never seen in CARLA" check, and its result is only indicative.
- **Test has no round speed limits and no speed limit 60**, because Town15 has none. Round signs are tested in val only.
- Train yield signs all come from Town07 (20 physical signs).
- A check by eye of 65 random labels found 2 doubtful ones: a very faint speed limit 60 in heavy rain, and a grey plate on a wall that is probably the back of a sign without a type.
- **Repeatability:** the plan (towns, weathers, seeds, frames, order of signs) can be run again, but CARLA does not repeat frames exactly: two runs with the same code and seed gave the same signs in the same order, with boxes 2 to 100 pixels apart. The zip on the Drive is the reference copy, also for the phase 1 sample.

Zip on the Drive (folder `Carla data`): `carla_full.zip`, 1.94 GB. Unzip it into `data/`. The format is described in `data/carla_full/README.md`. Link: https://drive.google.com/file/d/1Lb6b5xG-yfUFV0g8kuF9FecQiMYH4_if/view?usp=drive_link

## Dataset report and counting rules (M3-05)

```powershell
python -m carla_sim.dataset_report              # tables, figure, boxes.csv, crops of the signs without a GTSRB class
python -m carla_sim.dataset_report --classify   # also the classifier check of those signs (needs torch and best.pt)
```

The script only reads the dataset. It does not change `collect.py`, `common/` or the files of the Drive zip; it adds `boxes.csv` and `crops_not_in_gtsrb/` next to them. Anyone with the zip can make them again with the command above.

Outputs:

| File | Content |
|---|---|
| `report/results/m3_dataset_frames.csv` | Frames, frames without a sign and sign boxes per split, weather and map |
| `report/results/m3_dataset_by_class.csv` | Sign boxes per split, weather, class group and shape, with the `too_small` count and the "indicative" note |
| `report/results/m3_dataset_by_distance.csv` | Sign boxes per split, class group and distance bin |
| `report/results/m3_sign_width_carla_vs_gtsrb.csv` | Sign width in pixels, CARLA against GTSRB |
| `report/figures/m3_crops_by_weather.png` | 16 sample crops per weather type |
| `data/carla_full/boxes.csv` | One row per labeled box, with the marking columns `in_gtsrb` and `too_small` |
| `report/results/m3_not_in_gtsrb_confidence.csv` | With `--classify` only: the classifier's answer for every sign without a GTSRB class |

### Counting rules

Members 1 and 2 use these rules when they evaluate on CARLA data, so the numbers agree.

1. **One sign box = one line of a label file.** The detector is evaluated on all boxes.
2. **Classes.** A box with a row in `crops_index.csv` has a GTSRB class (1, 2, 3, 13 or 14). The classifier accuracy uses these boxes only.
3. **Not in GTSRB.** A box without a crop is a speed limit 40, a speed limit 90 or a sign plate without a CARLA type. The dataset does not record which, so the three are **one group, "not in GTSRB (40, 90 or untyped)"**, marked `in_gtsrb = 0` in `boxes.csv`. The detector counts them; the classifier accuracy leaves them out. For them the report gives how often the classifier's confidence is below `CLASSIFICATION_THRESHOLD` (0.50): `--classify`.
4. **Too small.** A box narrower than 12 px is marked `too_small = 1` and counted separately. In this dataset the count is **0**, because `collect.py` never labels a sign narrower than 16 px.
5. **Few examples.** A class with fewer than 100 crops in a split is reported on its own line with its number, and its result is called **indicative**. In this dataset that is every class in val and test (at most 81 crops each). Speed limit 50 is also reported on its own: 71 crops of about 10 physical signs, test only. Yield has 113 crops in train, 40 in val and 78 in test.
6. **Distance bins:** 5-10 m, 10-20 m, 20-30 m and over 30 m (`distance_m` of `crops_index.csv`, the distance from the camera to the sign plate). Boxes "not in GTSRB" have no recorded distance: bin "unknown".
7. **Shapes:** round, rectangle (US speed limit), octagon (stop), triangle (yield). Results for speed limits are reported per shape.
8. **Splits** are by driving run. Train only on train; test is for final results.

### Results

Frames: 2,100 (200 without a sign). Sign boxes: 2,088, of which 1,591 have a GTSRB class and 497 are not in GTSRB. Too small: 0.

| Group | Train | Val | Test |
|---|---|---|---|
| 1 Speed limit 30 | 347 | 70 | 52 |
| 2 Speed limit 50 | 0 | 0 | 71 |
| 3 Speed limit 60 | 401 | 81 | 0 |
| 13 Yield | 113 | 40 | 78 |
| 14 Stop | 209 | 56 | 73 |
| Not in GTSRB (40, 90 or untyped) | 459 | 38 | 0 |
| **All sign boxes** | **1,529** | **285** | **274** |

Sign boxes per weather: train 300 to 314, val 54 to 60, test 54 to 57 for every weather type (clear, cloudy, rain, dusk, night).

Boxes with a GTSRB class per distance bin:

| Split | 5-10 m | 10-20 m | 20-30 m | Over 30 m |
|---|---|---|---|---|
| Train | 176 | 497 | 333 | 64 |
| Val | 36 | 119 | 83 | 9 |
| Test | 60 | 138 | 68 | 8 |

Signs farther than 30 m are rare (81 of 1,591), because a sign is usually narrower than 16 px there.

**Size and blur compared with GTSRB.** CARLA signs are a little smaller than GTSRB signs: median width 28 px against 33 px, and 10% of the signs are under 17 px against 20 px (`m3_sign_width_carla_vs_gtsrb.csv`). Neither dataset has many signs under 16 px. Blur depends strongly on the weather: the sharpness of the crops at 64 x 64 (variance of the Laplacian, median of 200 crops) is 70 in clear weather, 64 cloudy, 52 dusk, 56 night and only 20 in rain. Night crops are readable but often overexposed and pale. The same sharpness was not measured on GTSRB, because the GTSRB images are not on this computer; by eye, rain and far crops are blurrier than typical GTSRB images.

### Not covered in this phase

Both are planned for the next phase as a small separate supplementary set (opt-in, default behavior of `collect.py` unchanged, never mixed into train, val or test):

- **Speed limit 40 against 90.** The current data has no crops of these signs and does not record which box is a 40, a 90 or an untyped plate, so they are reported only as one group.
- **Signs under 12 px.** The current data has no labels under 16 px, so "too small" is 0.

## Live test (M3-06)

```powershell
python -m carla_sim.live_demo                          # dummy models, Town15, clear, 60 simulated seconds
python -m carla_sim.live_demo --weather night --seconds 30
python -m carla_sim.live_demo --models real            # phase 3: the real detector and classifier
python -m carla_sim.live_demo --help
```

The car drives on the traffic manager's autopilot through the test town, obeys traffic lights and shares the road with 20 other cars. Every camera frame (1280 x 720, as in the dataset) goes through `run_pipeline`; the boxes are drawn with the sign name and the confidence, shown in a window ("CARLA live demo", press q to stop) and written to a video. The simulation runs in synchronous mode at 20 steps per simulated second, so the video plays at real speed whatever the speed of the computer.

- `--models dummy` (default) calls `common.dummies.run_pipeline`: one fixed box in the middle with a random class. It tests everything around the models.
- `--models real` calls `detector.pipeline.run_pipeline` (Member 2) with the real classifier (Member 1). It needs `torch`, `ultralytics`, `detector/weights/best.pt` and `classifier/weights/best.pt` (Drive folders `Detector` and `Classifier`) and stops with a list of what is missing. Nothing in `common/` is changed.
- Night uses the dataset setting: headlights, high beams and camera exposure +4.

Outputs: `data/videos/live_<models>_<map>_<weather>_s<seed>.mp4` (not in git), `report/results/m3_live_<models>_<map>_<weather>_s<seed>.csv` (one row per frame: frame, simulated and wall time, number of detections, each class with its confidence, pipeline and loop milliseconds) and one row per run in `report/results/m3_live_fps.csv`.

**Speed with the dummy models** (60 s run, 1,200 frames, this laptop: RTX 4060 Laptop GPU, Ryzen AI 9 HX 370, CARLA in Epic quality at 1280 x 720):

| | Result |
|---|---|
| Pipeline (`run_pipeline` alone) | 0.1 ms per frame |
| Whole loop (CARLA, pipeline, drawing, window, video) | **13.2 FPS** (target 10) |

The target is met. With the dummies almost all of the time is CARLA rendering the frame, plus drawing and writing the video. The real detector (YOLO at 960 px) and classifier run on the same GPU as CARLA, so the loop will be slower in phase 3: it stays at 10 FPS or more only if the two models together take less than about 25 ms per frame. If not, the options are a lower CARLA quality (`-quality-level=Low`), no window (`--no-show`) or a smaller detector input.

Test video (60 s, dummy models): `live_dummy_Town15_clear_s42.mp4` in the Drive folder `Carla data`. Link: https://drive.google.com/file/d/1GcsbRtEqH_3VxuKxQyr9m48KY0fncHll/view?usp=drive_link

## Real models before fine-tuning (M3-07)

```powershell
python -m carla_sim.test_with_dummies          # the harness with common/dummies.py: TEST PASSED
python -m carla_sim.experiments sweep          # val: threshold sweep and choice
python -m carla_sim.experiments test           # test: once per model (logged, a second run is refused)
python -m carla_sim.experiments speed          # ms per stage, GPU and CPU
python -m carla_sim.experiments false-alarms   # class given to the false alarms (no new run)
```

Needs `torch`, `ultralytics`, `pandas` and `matplotlib` in `carla_env` (PyTorch with CUDA: `python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126`). No CARLA server: the saved frames of `data/carla_full` are used.

**Weights** (downloaded 19 December 2026, never committed):

| Role | Drive file | Saved as | Size | md5 |
|---|---|---|---|---|
| Detector, both runs | `Detector/best_n1280.pt` | `detector/weights/best.pt` | 5,579,290 bytes | `747c6d7075fd54bee6b5d65d070c4dbd` |
| Classifier `before` (GTSRB only) | `Classifier/best.pt` | `classifier/weights/best_gtsrb.pt` | 3,308,309 bytes | `85543bf6381b9d76533a50900ef12adf` |
| Classifier `carla_ft` | `Classifier/best_carla.pt` | `classifier/weights/best.pt` | 3,308,629 bytes | `52956d1dd301c16476a051d5d22d4479` |

`carla_ft` was fine-tuned by Member 1 on the CARLA train crops (plus GTSRB, CURE-TSR and synthetic speed limit plates) and used the val crops to choose its epoch. The detector has never seen CARLA. The thresholds in `common/interface.py` are 0.10 (detection) and 0.50 (classification); the harness takes its own thresholds as arguments and does not change `common/`.

**Method.** The same as Member 2's GTSDB evaluation (`detector/pipeline_eval.py`), with the M3-05 counting rules: IoU of 0.5 or more, signs = label boxes with a GTSRB class, "not in GTSRB" boxes count for the detector only, a false alarm is any output (score >= t, confidence >= c) that is not a correct detection, per frame of the split (also frames without a sign). All definitions are in the docstring of `experiments.py`.

**Choice of thresholds.** Sweep on val only: detection 0.10, 0.15, 0.25, 0.40 x classification 0.35, 0.50, 0.65 (`sim_to_real_sweep_val.csv`). The choice uses the `before` rows only, because `carla_ft` chose its epoch on val; the `carla_ft` sweep is for information. Rule: highest end-to-end rate, within 0.005 of it the fewest false alarms per image, then the higher detection threshold. **Chosen: detection 0.10, classification 0.35** (`sim_to_real_choice.csv`). Both lie at the low end of the sweep.

**Test runs made** (`sim_to_real_test_runs.csv`): two, on 19 December 2026 at 12:27, one per model, at 0.10 / 0.35. No other test run.

### Results

| Data | Model | Detector recall | Classifier accuracy on found boxes | End-to-end rate | False alarms per image |
|---|---|---|---|---|---|
| GTSDB val (real photos, Member 2) | before | 0.944 | | 0.931 | 0.021 |
| GTSDB val (real photos, Member 2) | carla_ft | 0.944 | | 0.936 | 0.026 |
| CARLA val | before | 0.705 | 0.764 | 0.539 | 0.033 |
| CARLA val | carla_ft (optimistic) | 0.705 | 0.989 | 0.696 | 0.080 |
| **CARLA test (Town15)** | **before** | **0.540** | **0.946** | **0.511** | **0.340** |
| **CARLA test (Town15)** | **carla_ft** | **0.540** | **0.993** | **0.537** | **0.353** |

All at detection 0.10 and classification 0.35 (`sim_to_real_gtsdb.csv`, `sim_to_real.csv`, which also has the rows per weather, distance and class).

End-to-end rate per class:

| Class (shape) | Val before | Val carla_ft | Test before | Test carla_ft |
|---|---|---|---|---|
| 1 Speed limit 30 (round) | 0.818 | 0.848 | - | - |
| 1 Speed limit 30 (rectangle) | 0.000 | 0.000 | 0.000 | 0.000 |
| 2 Speed limit 50 (rectangle) | - | - | 0.000 | 0.000 |
| 3 Speed limit 60 (round) | 0.260 | 1.000 | - | - |
| 3 Speed limit 60 (rectangle) | 0.000 | 0.000 | - | - |
| 13 Yield | 0.975 | 0.975 | 0.987 | 1.000 |
| 14 Stop | 0.964 | 0.982 | 0.863 | 0.945 |

Every class has fewer than 100 signs in val and test, so every per-class result is indicative. Class 2 on test is in addition **not fully blind**: Member 1 compared four candidate classifiers on the Town15 crops and added the synthetic plates after class 2 failed there (about 10 physical signs).

### What the results show

1. **The detector does not find US-style rectangular speed limits.** On val it finds 0 of 68 at threshold 0.10; the highest score it gives any of them is 0.06 (speed limit 30) and 0.27 (speed limit 60). GTSDB has only round German signs. Round speed limits, stop and yield are found at 88 to 100%. Town15 has only rectangular speed limits, so on test every speed limit is lost at the detector, whatever the classifier. This is the main sim-to-real gap, and it is the detector's. Member 2 is told, for the detector fine-tuning.
2. **The GTSRB-only classifier misreads round speed limit 60** (26% end to end on val, although the detector finds all of them); `carla_ft` reads them all. On test, `carla_ft` raises stop from 86% to 95% and yield from 99% to 100%. Because the speed limits are lost before the classifier, the end-to-end gain of `carla_ft` on test is small (0.511 to 0.537).
3. **Most test false alarms are real signs without a label.** Town15 has blue "roundabout mandatory" signs and "bumpy road" warning signs, which CARLA gives no type and no traffic-sign box, so they are not in the labels. The pipeline names them correctly, and they count as background: 84 of the 102 test false alarms of `before` (51 roundabout mandatory, 33 bumpy road), 85 of 106 for `carla_ft` (`sim_to_real_false_alarm_classes.csv`, figure `m3_failures_*.png`). The false-alarm rate of test (0.34 per image) is therefore far too high; on val (0.03) it is close to GTSDB (0.02).
4. **Weather.** On test, rain has the lowest detector recall (0.44) and dusk the most false alarms (0.65 per image, mostly the roundabout signs in low sun).

### Failure figures

`report/figures/m3_failures_before.png` and `m3_failures_carla_ft.png`: the 12 test frames with the most failures, with every failure marked: MISSED (red), WRONG class (orange), FALSE box (magenta), correct (green). The list is in `report/results/m3_failures_<models>.csv`.

### Speed

Median of 30 CARLA test frames (1280 x 720), warm, with the real `detect()`, `crop_with_margin` and `classify_batch` (`m3_speed.csv`):

| Device | Detect | Crop | Classify | Detector + classifier |
|---|---|---|---|---|
| RTX 4060 Laptop GPU | 21.8 ms | 0.18 ms | 2.2 ms | **24.0 ms** |
| CPU (Ryzen AI 9 HX 370, 24 threads) | 118.5 ms | 0.2 ms | 4.4 ms | 122.9 ms |

On the GPU, detector plus classifier stay just under the budget of about 25 ms per frame. This was measured without CARLA running; in the live demo CARLA shares the GPU, so the real loop speed is measured there (M3-09).

## Supplementary set (M3-11)

A second CARLA set for the later fine-tuning (M1-08 classifier, M2-07 detector): **all speed limits (30, 40, 60, 90), far and small signs, and new towns for val and test**. It is separate from `carla_full`: never mixed into its train, val or test, and `carla_full.zip` is unchanged.

```powershell
python -m carla_sim.collect_extra --dry-run   # the plan: 40 runs, 2,000 frames
python -m carla_sim.collect_extra             # about 2 hours; run again to continue after a stop
python -m carla_sim.collect_extra --run 11    # only one run of the plan
python -m carla_sim.extra_report              # the count tables in report/results/
```

Result: **2,000 frames, 2,416 sign boxes, 1,575 GTSRB crops** (plus crops of speed limits 40 and 90 without a GTSRB class), `check_dataset.py`: CHECK PASSED. Output folder `data/carla_extra`.

Plan: every town is in one split only, so the three splits have different physical signs. Five weathers per town (clear, cloudy, rain, dusk, night), as in carla_full.

| Split | Towns | Runs | Frames | Note |
|---|---|---|---|---|
| extra_train | Town04, Town05, Town06, Town07 | 20 | 1,200 | the towns of carla_full train and val |
| extra_val | Town02, Town03, Town10HD | 15 | 600 | never seen by the models, so val is not optimistic |
| extra_test | Town01 | 5 | 200 | never used to train or to choose a threshold |

Town15 (carla_full test) is not used. Every run uses `--balance`, `--label-untyped`, `--all-types` (crops also for 40 and 90, in `crops/not_in_gtsrb/`), `--boxes-csv`, `--min-width 8` (boxes under 12 px are marked `too_small`) and `--far --far-every 3`: of each sign type, two signs are driven to from 32 to 38 m away (near and medium frames), then one from 55 to 75 m away (far frames). Dusk and night use the carla_full settings (headlights; at night also high beams and exposure +4).

### Speed limits CARLA 0.9.16 has

Speed limit types with a visible plate (`sign_visibility.csv`, all towns including the additional maps; number of visible signs per town). There is no 70, 80 or 100.

| Type id | Towns (visible signs) | Shape | GTSRB class | In this set |
|---|---|---|---|---|
| `speed_limit.30` | Town01 11, Town02 12, Town03 7, Town04 19, Town05 8, Town06 16, Town07 26, Town11 9, Town13 126, Town15 100 | round in Town01 to Town05; rectangle in Town03 (5 of 7), Town05, Town06, Town07, Town11, Town13, Town15 | 1 | yes |
| `speed_limit.40` | Town04 2, Town05 2, Town06 23, Town07 14 | rectangle | none | extra_train only |
| `speed_limit.50` | Town13 7, Town15 10 | rectangle | 2 | no (Town15 is carla_full test, Town13 failed) |
| `speed_limit.60` | Town01 5, Town02 7, Town03 2, Town04 13, Town05 4, Town06 20, Town13 2 | round in Town01 to Town05; rectangle in Town04 (some), Town05 (2 of 4), Town06, Town13 | 3 | yes |
| `speed_limit.90` | Town01 5, Town02 2, Town03 2, Town04 28, Town05 6, Town06 12, Town11 8, Town12 22, Town13 48 | round in Town01 to Town05; rectangle in Town06, Town11, Town12, Town13 | none | yes |
| `speed_limit.120` | Town13 10 | rectangle | none | no (Town13 failed) |

Town12 and Town13 plates are US mph plates: the printed number differs from the type id (30 shows 20, 50 shows 30, 60 shows 60, 90 shows 55, 120 shows 75). Town12 also has 8 stop signs and Town13 133 stop and 8 yield signs.

### How the plan was settled

1. **No signs can be placed.** `probe_signs.py` found no speed limit, stop or yield blueprints, only bus stops and street-name signs (`sign_blueprints.csv`, `sign_spawn_test.csv`). So the set uses the signs the towns already have.
2. **Town12 and Town13 were dropped.** Their speed limit plates are US mph plates whose number does not match the type id (for example `speed_limit.90` shows 55), so `collect.py --mph-plates` gives them no class. Town13 failed to load in the pilot (see below), and Member 1 agreed to leave both out.
3. **Pilot** (200 frames, Town06, Town07 and Town02, `data/carla_extra_pilot`, `carla_extra_pilot.zip` on the Drive, md5 `0283ce089be48bf4ffa91a84e8e8d264`, 192,937,279 bytes): labels and crops correct, but 56% of the boxes were over 30 m and every speed limit 40 crop was unreadable, because every sign was driven to from far away.
4. **Route fix** (`--far-every`): the first full run (Town06) with the pilot route gave 7, 13, 4 and 6 readable crops for 30, 40, 60 and 90. With two near starts for every far one, 72% of the crops are readable instead of 48%. That first try was set aside and run again.
5. **Town11 was replaced by Town01** as extra_test (see below).

Member 1 kept 60 frames per run for extra_train and 40 for extra_val and extra_test, and asked for the real counts.

### Counts

Readable = crop at least 16 px wide. Physical signs = visible signs of that type in the split's towns (`sign_visibility.csv`, all shapes together).

| Split | Sign | Shape | Physical signs | Crops | Readable | Over 30 m |
|---|---|---|---|---|---|---|
| extra_train | speed limit 30 | rectangle | 69 | 307 | 148 | 132 |
| extra_train | speed limit 30 | round | 69 | 129 | 70 | 61 |
| extra_train | speed limit 40 | rectangle | 41 | 225 | 149 | 61 |
| extra_train | speed limit 60 | rectangle | 37 | 141 | 86 | 43 |
| extra_train | speed limit 60 | round | 37 | 96 | 77 | 19 |
| extra_train | speed limit 90 | rectangle | 46 | 94 | 66 | 19 |
| extra_train | speed limit 90 | round | 46 | 140 | 81 | 54 |
| extra_train | stop | octagon | 24 | 116 | 106 | 15 |
| extra_train | yield | triangle | 21 | 135 | 105 | 39 |
| extra_val | speed limit 30 | rectangle | 19 | 46 | 37 | 2 |
| extra_val | speed limit 30 | round | 19 | 211 | 125 | 80 |
| extra_val | speed limit 60 | round | 9 | 86 | 76 | 10 |
| extra_val | speed limit 90 | round | 4 | 95 | 82 | 12 |
| extra_val | stop | octagon | 3 | 116 | 112 | 6 |
| extra_test | speed limit 30 | round | 11 | 134 | 80 | 46 |
| extra_test | speed limit 60 | round | 5 | 58 | 53 | 4 |
| extra_test | speed limit 90 | round | 5 | 47 | 30 | 17 |

Targets of the issue (step 9, `m3_extra_targets.csv`): every speed limit CARLA has, at least 150 crops in extra_train and 100 in extra_val and extra_test, from at least 5 physical signs per split:

| Speed limit | extra_train crops (signs) | extra_val crops (signs) | extra_test crops (signs) |
|---|---|---|---|
| 30 | **436** (69) | **257** (19) | **134** (11) |
| 40 | **225** (41) | 0 (0) | 0 (0) |
| 50 | 0 | 0 | 0 |
| 60 | **237** (37) | 86 (9) | 58 (5) |
| 90 | **234** (46) | 95 (4) | 47 (5) |
| 120 | 0 | 0 | 0 |

Bold = target met. Met for every speed limit in extra_train except 50 and 120, and for 30 in all splits. Not met: 40, 60 and 90 in extra_val and extra_test, because the never-seen towns have few physical signs (Town02 and Town03: 9 of 60 and 4 of 90; Town01: 5 and 5; no 40 outside Town04 to Town07), and 50 and 120 anywhere (only in Town15, which is carla_full test, and Town13, which failed to load). The physical signs of extra_val and extra_test differ from extra_train (one town in one split), and 620 crops are over 30 m (target 300, met).

Targets of Member 1: at least 100 readable crops in extra_train for 30, 60, 90, stop and yield (met: 218, 163, 147, 106, 105); speed limit 40 reported as it is (149 readable in extra_train); at least 300 crops over 30 m (met: 620). Readable crops per weather are nearly equal (170 to 184 per weather in extra_train). More tables in `report/results/`: `m3_extra_by_class.csv`, `m3_extra_by_weather.csv`, `m3_extra_by_distance.csv`, `m3_extra_targets.csv`.

Gaps, to report honestly:

- **extra_test (Town01) has round signs only**: speed limits 30, 60 and 90, no rectangles, no stop, no yield, no 40. Rectangle results come only from extra_val (Town03) and from carla_full test (Town15). Readable crops in extra_test: 80 (30), 53 (60), 30 (90), from 11, 5 and 5 physical signs.
- **extra_val**: no yield (Town10HD's one yield sign was never reached), no 40, stop from only 3 physical signs (Town10HD; the 20 stop actors of Town03 are invisible markers), speed limit 90 from 4 physical signs, and rectangles only from Town03 (5 speed limit 30 signs).
- **Speed limit 40 is in extra_train only** (the only 40 signs are in Town04 to Town07).
- **Speed limit 50 is missing**: its only real signs are in Town15 (carla_full test), which is not used.
- 693 of the 2,176 crops (GTSRB and not) are under 16 px, 593 of them over 30 m. They are blurry blobs, kept for the detector; `too_small = 1` marks boxes under 12 px.

### Large maps: Town11, Town12 and Town13 failed

These are large maps: CARLA loads them piece by piece around the car. When `collect.py` puts the car down before a sign, that piece is not loaded yet. The car lands on empty grass and no sign is ever seen, and other cars far away are put to sleep, which stops the run with "trying to operate on a destroyed actor". Two fixes were tried on Town11, both without other cars (`--traffic 0`):

1. Hold the car without physics until the ground under it is loaded. It found the grass landscape at once (it is always loaded) while the road and signs were still missing.
2. Wait up to 30 s of real time until the ground under the car is a road. The car still stayed on empty grass.

Neither worked, so Town01 replaced Town11 as extra_test (agreed with Member 1). Both fixes stay in `collect.py` as the opt-in option `--large-map`. The frames saved on empty ground were removed from the set.

### Changes to collect.py (all opt-in)

`--far-every K` and `--large-map` are new; with neither option a run gives the same frames as before (checked with the simulated test of M3-04: byte-identical output for a plain run and a `--far` run). `collect_extra.py` prints, after each run, a table of crops and readable crops per sign type and shape.

Zip on the Drive (folder `Carla data`): `carla_extra.zip`, 1,987,462,145 bytes (1.85 GB), md5 `db7f867befe17b26e099898aa0dc1f1d`. Unzip it into `data/`; the format is described in `data/carla_extra/README.md`. Link: https://drive.google.com/file/d/1AvYIL8AN4COq0K7kqSdQlCCuNrMDsqgq/view?usp=drive_link

## Blind towns: the current pipeline on extra_val (M3-08)

`blind_eval.py` measures the pipeline on the 600 frames of `carla_extra` extra_val (Town02, Town03, Town10HD), towns no model has trained on. Nothing is trained and no threshold is chosen here: detection 0.10 and classification 0.50, the deployed values. extra_test (Town01) and carla_full test (Town15) were not opened.

```powershell
python -m carla_sim.blind_eval            # a few minutes on the GPU; a second run uses the saved detections
python -m carla_sim.blind_eval --dummy    # code check without weights, writes nothing to report/
```

The weights are recognised by their md5, so the file names do not matter: detectors `best_n1280.pt` (baseline) and `best_carla_r1.pt` (round 1), classifiers `best_carla.pt` and `best_gtsrb.pt`. The decision rule, `report/m3_blind_decision_rule.md`, was committed before the first run (9f89bca). The current pipeline, round 1 + `best_carla`, decides; the other three pairs are for comparison.

### Headline: label boxes of 16 px or more

Recall, accuracy and end-to-end count the 350 signs with a GTSRB class (speed limits 30 and 60, stop).

| Detector | Classifier | Detector recall | Classifier accuracy on found | End-to-end | False alarms per image |
|---|---|---|---|---|---|
| baseline | best_carla | 0.866 | 0.997 | 0.863 | 0.047 |
| baseline | best_gtsrb | 0.866 | 0.782 | 0.677 | 0.015 |
| **round 1** | **best_carla** | **0.977** | **0.994** | **0.971** | **0.058** |
| round 1 | best_gtsrb | 0.977 | 0.661 | 0.646 | 0.018 |

For reference, round 1 + `best_carla` on carla_full val: recall 0.996, end-to-end 0.984, false alarms 0.080. So the drop from the known towns to the blind ones is small.

Per class (round 1 + `best_carla`): speed limit 30 round 0.992 end-to-end (125 signs), 30 rectangle 0.784 (37), 60 round 0.987 (76), stop 1.000 (112). No sign was read as a wrong class; every lost sign was missed by the detector (8) or read with too little confidence (2).

**Boxes of 8 to 15 px, reported on their own:** recall 0.096 (21 of 218) for round 1 and 0.138 (30 of 218) for the baseline. Such signs are a median of 41 m away. Round 1 was trained on labels of at least 16 px, so it had no reason to learn smaller ones.

### Gaps found with the rule

| Gap (round 1 + best_carla) | Boxes | Value | Goes to |
|---|---|---|---|
| shape: rectangle | 37 | recall 0.784 | M2-12 |
| plates without a type (shape "unknown" and sign type "untyped", the same boxes) | 37 | recall 0.189 | M2-12 |
| weather: cloudy | 99 | recall 0.899 | M2-12 |
| weather: rain | 87 | recall 0.897 | M2-12 |
| distance: 10-20 m | 249 | recall 0.896 | M2-12 |
| speed limit 90 read as a GTSRB class | 76 | 14.5% (11 plates) | M1-08 |

No GTSRB class is under the 0.95 accuracy limit. What is behind the gaps (looked at after the run; it does not change the rule or the list):

- **Rectangles are a real detector gap, for far signs.** All 8 misses are speed limit 30 plates in Town03, 16 to 23 px wide and 21 to 26 m away; nearer ones are all found. The baseline found 0 of 37. Only 5 physical signs are behind these 37 boxes, so the value is rough.
- **Cloudy, rain and 10-20 m are not separate problems.** They fall below 0.90 because of the plates without a type. Without those plates recall is 0.978 (cloudy), 0.963 (rain) and 1.000 (10-20 m); see "typed signs only" in `m3_blind_detector.csv`.
- **Plates without a type** are mostly small white and grey plates in Town10HD. They have no GTSRB class, so finding them would not add a correct announcement. Whether the detector should learn them is a decision for Members 1 and 2.
- **Speed limit 90 is announced as 30: a real classifier gap, and a wrong speed.** All 11 are read as speed limit 30, with confidence 0.50 to 0.85; 8 of them are at night. `best_gtsrb` does this 0 times, but it reads almost no speed limit 60 in CARLA (3 of 76), so going back to it is not a solution. extra_val has no speed limit 40, so 40 is not measured here. The 90s come from 4 physical signs.
- The other 6 missed typed signs are round 90 signs in Town02, 16 to 19 px wide, 23 to 28 m away.

### False alarms: most are real signs without a label

The raw number, 0.058 per image, is 35 outputs in 600 frames. All 35 were checked by eye (`blind_review.csv`):

| What it is | Count |
|---|---|
| Real sign read correctly, no label: closer than 5 m or cut by the frame edge | 15 |
| Real yield sign read correctly; its label box has no CARLA type | 4 |
| Speed limit 90 read as 30 | 11 |
| Something else: tree trunk, leaves, car wheel, grey round plate, edge of a round sign | 5 |

So 16 are real failures: **0.027 per image**. The raw number stays in the tables. Only the current pipeline was checked; the raw numbers of the other pairs are upper bounds too.

`report/figures/m3_blind_failures.png` shows 12 failure frames: 6 misses (random, seed 42) and the 6 most confident real wrong readings or false boxes, each with an enlarged view.

### Files

`report/results/`: `m3_blind_detector.csv`, `m3_blind_pipeline.csv`, `m3_blind_false_alarms.csv`, `m3_blind_unknown_plates.csv`, `m3_blind_gaps.csv`, `m3_blind_failures.csv`, `m3_blind_reference.csv`. Every file has the md5 of the weights.

## Final models on the blind towns (M3-13)

The same measurement as M3-08 with the final classifier. Only the classifier changed: `best_carla_v2` (M1-08) was also trained to stay unsure on speed limits 40 and 90. The detector is still round 1, because round 2 was not accepted (M2-12). Thresholds stay 0.10 and 0.50, enhancement is off.

```powershell
python -m carla_sim.blind_eval --final    # needs the saved detections of the M3-08 run
```

| Part | File on the Drive | md5 |
|---|---|---|
| Detector | `Detector/best_carla_r1.pt` | `2e3609a303cd8010901f325a0d818cc9` |
| Classifier before | `Classifier/best_carla.pt` | `52956d1dd301c16476a051d5d22d4479` |
| Classifier after | `Classifier/best_carla_v2.pt` | `6e317ca80ae05ce30b6fd11365a3cf73` |

Both classifiers read the same 501 crops, cut from the saved M3-08 boxes. The `best_carla` crops were classified again and gave all the M3-08 counts (246 values compared).

### Before and after

600 extra_val frames, label boxes of 16 px or more.

| | Before (`best_carla`) | After (`best_carla_v2`) | Limit of the issue |
|---|---|---|---|
| Detector recall | 0.977 | 0.977 | |
| Classifier accuracy on found signs | 0.994 | 0.991 | |
| **End-to-end** | 0.971 (340 of 350) | **0.969** (339 of 350) | at least 0.961: pass |
| **Found 90 plates read as a sign** | 11 of 76 (14.5%) | **0 of 76** | under 5%: pass |
| **False alarms, raw** | 35 (0.058 per image) | **24** (0.040 per image) | not above 0.058: pass |
| False alarms, real mistakes (checked by eye) | 16 (0.027 per image) | **5** (0.008 per image) | |
| Speed limit 30, round (125 signs) | 0.992 | 0.992 | |
| Speed limit 30, rectangle (37) | 0.784 | 0.784 | |
| Speed limit 60, round (76) | 0.987 | 0.974 | |
| Stop (112) | 1.000 | 1.000 | |

The class rows are end-to-end rates.

- **The speed limit 90 problem is solved here.** The highest confidence on a found 90 plate is now 0.29, well under the threshold of 0.50.
- **The cost is one sign**: a speed limit 60 in heavy rain (Town03, 39 px) whose confidence went from 0.51 to 0.49. One sign is within the noise.
- **False alarms:** the 19 real signs without a matching label are still there, read correctly. The 5 real mistakes are the same boxes as in M3-08: a tree trunk, leaves, a car wheel, a grey round plate and the edge of a round sign.

On their own lines, never a gap:

- Boxes of 8 to 15 px: end-to-end 0.147 before and after.
- Plates without a type: 7 of 37 found (16 px or more). The detector is not meant to learn them.

### Limits

- **extra_val is not fully blind anymore.** No final model was trained on it and no epoch was chosen on it, but the gaps were found on it and M1-08 was accepted on it. Town15 and Town01 are the final test (M3-12); they were not opened here.
- **Speed limit 40 is not in extra_val.** The 90 result comes from 4 physical signs.
- **Far rectangular signs stay a known limitation**: 29 of 37 found, all 8 misses 21 to 26 m away. No third detector round is planned.

Tables in `report/results/`: `m3_final_blind_before_after.csv`, `m3_final_blind_pipeline.csv`, `m3_final_blind_detector.csv`, `m3_final_blind_unknown_plates.csv`, `m3_final_blind_false_alarms.csv`. The `m3_blind_*` files of M3-08 are unchanged.

## Final test (M3-12)

The final numbers of the project, measured once on Town15 (300 frames) and Town01 (200 frames). The plan, `report/m3_final_test_plan.md`, was committed before the test (abdc9a2). The code was tested on extra_val first. It did not crash, and nothing was changed after the test: no training, no threshold, no other model.

```powershell
python -m carla_sim.final_test --rehearsal   # the same code on extra_val
python -m carla_sim.final_test               # the test; a second start only rebuilds the tables from the saved outputs
```

**Final pipeline (run A):** `best_carla_r1.pt` (md5 `2e3609a303cd8010901f325a0d818cc9`) and `best_carla_v2.pt` (md5 `6e317ca80ae05ce30b6fd11365a3cf73`), thresholds 0.10 and 0.50, enhancement off.

![Runs A and B on GTSDB val, Town15 and Town01](../report/figures/m3_final_test.png)

### Results

Signs of 16 px or more (GTSDB: all sizes). A is the final result, whatever the other runs show.

| Set | Run | Signs | Detector recall | Classifier accuracy on found | End-to-end | False alarms per image, raw |
|---|---|---|---|---|---|---|
| **Town15** | **A: final** | 274 | 0.985 | 0.741 | **0.730** | 0.330 (99) |
| | B: before any CARLA training | 274 | 0.540 | 0.926 | 0.500 | 0.303 (91) |
| | C: A with the older classifier `best_carla` | 274 | 0.985 | 0.741 | 0.730 | 0.340 (102) |
| | D: A with the round 2 detector | 274 | 1.000 | 0.737 | 0.737 | 0.383 (115) |
| **Town01** | **A: final** | 133 | 0.977 | 0.992 | **0.970** | 0.050 (10) |
| | B | 133 | 0.940 | 0.584 | 0.549 | 0.025 (5) |
| | C | 133 | 0.977 | 0.985 | 0.962 | 0.065 (13) |
| | D | 133 | 0.985 | 0.992 | 0.977 | 0.050 (10) |
| **GTSDB val** (real photos) | **A: final** | 360 | 0.956 | 0.991 | **0.947** | 0.009 (2) |
| | B | 360 | 0.944 | 0.982 | 0.928 | 0.009 (2) |

Run A per class:

| Set | Class | Label boxes | Visible signs in the town | Times driven to | Found | Read correctly | End-to-end |
|---|---|---|---|---|---|---|---|
| Town15 | Speed limit 30, rectangle | 52 | 100 | 13 | 50 | 49 | 0.942 |
| Town15 | **Speed limit 50, rectangle** | 71 | 10 | 15 | 69 | **0** | **0.000** |
| Town15 | Yield | 78 | 55 | 11 | 78 | 78 | 1.000 |
| Town15 | Stop | 73 | 7 | 11 | 73 | 73 | 1.000 |
| Town01 | Speed limit 30, round | 80 | 11 | 15 | 77 | 77 | 0.963 |
| Town01 | Speed limit 60, round | 53 | 5 | 11 | 53 | 52 | 0.981 |

"Times driven to" counts the approaches in these frames, so the label boxes come from far fewer separate signs than the box numbers suggest. Shape, weather and distance are in `m3_final_test_results.csv`.

### What the results show

- **CARLA training helped in both towns and did not cost anything on real photos.** End-to-end rose from 0.500 to 0.730 in Town15, from 0.549 to 0.970 in Town01, and from 0.928 to 0.947 on GTSDB.
- **Speed limit 50 is not read in CARLA, and that is the main weakness.** The detector finds 69 of 71 plates, but the classifier is never sure enough. Its first guess is right for 63 of the 69, with a median confidence of 0.24, under the threshold of 0.50. So the pipeline stays silent: it announces no wrong speed for them. The round German 50 on GTSDB is read 22 of 22 times. The likely reason is that CARLA has rectangular 50 plates only in Town15 (the test town) and Town13 (it did not load), so none could be used for training.
- **That one class explains most of the loss in Town15.** The other 203 signs are found and read 200 times (0.985). This is given as an explanation; the result stays 0.730.
- **Effect of M1-08 (A against C):** in Town01, 0 of 30 speed limit 90 plates are read as a sign, against 3 of 30 before, all as 30. For speed limit 50, `best_carla` read 2 of 71 correctly and announced 2 as speed limit 60; `best_carla_v2` announces none of them.
- **Missed signs of 16 px or more:** 4 in Town15 (two 30s and two 50s) and 3 in Town01, all rectangular or round speed limits 20 to 30 m away.

### On their own lines

| Line | Town15 | Town01 |
|---|---|---|
| Speed limit 50, end-to-end: A / C | 0 of 71 / 2 of 71 | none in this town |
| Speed limits 40 and 90 read as a sign: A / C | none in this town | 0 of 30 / 3 of 30 (only 90) |
| Plates without a type | no labels in this set | none in this town |
| Signs of 8 to 15 px, end-to-end: A | no labels in this set | 0.153 (9 of 59) |

The round 2 detector (run D) finds more small signs in Town01: 52 of 59, against 10 of 59 for round 1. It was not accepted in M2-12 because of the rectangles, and it stays a comparison.

### False alarms of run A, checked by eye

| | Raw | Real signs read correctly | Real mistakes | Real mistakes per image |
|---|---|---|---|---|
| Town15 | 99 | 93 | **6** | 0.020 |
| Town01 | 10 | 9 | **1** | 0.005 |

- **Real signs read correctly:** in Town15, 83 are roundabout and bumpy road signs, for which CARLA has no type and so no label. The others are too close, cut by the frame edge or too small to have a label.
- **Real mistakes:** 5 times a blue sign of a shared path for bicycles and pedestrians is read as "Ahead only", once an overexposed white sign as Yield, and once the edge of a round sign as Stop.

Every false alarm is in `m3_final_test_false_alarms.csv`, the verdicts are in `carla_sim/final_test_review.csv`. The runs B, C and D were not checked, so their raw numbers include real signs too.

### Limits

- **Town15 was already measured with older models** (M3-07 and classifier comparisons), and the synthetic plates were added because of speed limit 50 there. It was never used for training.
- **Town01 was never run with any model before**, but it has only round speed limits 30, 60 and 90.
- **GTSDB val is not a blind test**: it helped to choose the detector and the threshold. It is counted as in M2-06 (235 images with signs, 360 signs; one box with a broken label is left out). With that box the detector finds 345 of 361, the number of M2-07.
- Frames of one approach look alike, so differences of a few signs between runs are within the noise.

Tables in `report/results/`: `m3_final_test_summary.csv`, `m3_final_test_results.csv`, `m3_final_test_own_lines.csv`, `m3_final_test_false_alarms.csv`, `m3_final_test_runs.csv`.

## Demo video with the final models (M3-09)

**Video:** https://drive.google.com/file/d/1sJ7eqG6Bx4WYptDfKAabuXH7_9Qoc9n2/view (3:36 min, 1920 x 1080, `m3_demo_final.mp4`, md5 `8f37c53c1a15b6fe14e011f2909935f4`, Drive folder `Carla data`). It is not in git.

Three drives with the final models (`best_carla_r1.pt`, `best_carla_v2.pt`, thresholds 0.10 and 0.50), in two towns that no model was trained on. The autopilot drives; the routes were chosen because they pass many signs.

| Drive | Signs passed | Read correctly | Missed | Wrong |
|---|---|---|---|---|
| Town15, clear day | 4 (yield 2, speed limit 30 rectangle 2) | 4 | 0 | 2 |
| Town01, heavy rain | 4 (speed limit 60 round 2, 30 round 2) | 4 | 0 | 1 |
| Town15, night | 8 (stop, yield 3, speed limit 30 rectangle 2, bumpy road, roundabout) | 8 | 0 | 0 |
| **All** | **16** | **16** | **0** | **3** |

Counted by eye: signs of the 43 known classes, at least 16 px wide in the 1280 x 720 picture of the models and not hidden. "Wrong" means that something else was announced as a sign; repeats within 2 seconds count once. 16 signs are a demonstration, not a measurement: the numbers of the project are in "Final test (M3-12)".

What goes wrong, with a caption in the video:

- **A no-stopping sign is announced as "Stop"** (Town15, clear day), once from far and once from close by, with confidence 0.50 to 0.76. It is not one of the 43 classes, so the pipeline should stay silent. At night the same kind of sign is correctly not announced.
- **A house wall is announced as "Vehicles over 3.5 tons prohibited"** for one moment (Town01, rain, confidence 0.70).
- **The tracker loses some signs and announces them again.** The small roundabout sign is announced four times. The video shows repeats within 2 seconds once; two far signs of the night drive still appear twice.
- Not in these drives: US-style speed limit 50 signs, which are found but not read (0 of 71 in the final test).

The speed limit 90 in the rain drive is correctly not announced.

**Speed** (RTX 4060 Laptop, 1000 frames per drive): the pipeline with the tracker runs at 33 to 36 FPS while CARLA uses the same GPU. The recording loop runs at 4.6 to 4.9 FPS, under the target of 10 from M3-06: the pipeline takes about 15% of the loop, the rest is CARLA rendering in 1080p, the live window and the video file. The simulation waits for every frame, so the video plays at real speed.

```powershell
python -m tools.check_setup      # must say READY
python -m carla_sim.live_demo --models real --route signs --map Town15 --weather clear --seconds 50
python -m carla_sim.live_demo --models real --route signs --map Town01 --weather rain --seconds 50
python -m carla_sim.live_demo --models real --route signs --map Town15 --weather night --seconds 50 --want stop "speed limit 50"
python -m carla_sim.demo_video --script carla_sim/demo_script.json    # captions, end screen, one video; no CARLA needed
```

`live_demo.py` records the plain picture and what the pipeline said to `data/videos/raw/`; `demo_video.py` draws the overlay from them, so captions can be changed without driving again. The camera records 1920 x 1080 and the models get the same picture as 1280 x 720. A red light turns green when the car stops at it. The file on the Drive is the same video, converted to H.264 with ffmpeg. The first drive was planned with an earlier version of the route planner, so the first command can now choose another route.

## Known problems

- **The simulator stopped answering.** Once, loading Town01 did not finish within 60 seconds and the script stopped with `time-out of 60000ms while waiting for the simulator`. The next run could not connect at all. The cause was not found. What worked: close CARLA completely (end every `CarlaUE4` process in Task Manager), start it again, wait until the city is visible and rerun the script. Town01 then loaded in 11 seconds. `test_connection.py` now also waits longer, up to `--timeout` seconds (default 240) for the server and again for the map.

- **`collect.py` ended without a message while cleaning up.** The probable cause is destroying cars that the traffic manager still drives. The cars now leave the autopilot first, and all files are written before the clean-up. It did not happen again.

Good to know:

- Start the server before running any script, otherwise the script stops with a time-out error.
- If a script is killed while it runs, the CARLA window can stay frozen, because the server is still waiting for the next tick. Restart the server.

## Data

The CARLA dataset is not in git. The phase 1 sample is `carla_sample_200.zip` in the `Carla data/` folder of the shared Drive. Unzip it into `data/`; the format is described in `data/carla/README.md`. Link: https://drive.google.com/drive/folders/1KQEfQ0OXF5Id-ErJ451UJvRxITddxqTJ?usp=drive_link
