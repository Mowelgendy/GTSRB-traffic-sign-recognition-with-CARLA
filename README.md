# Traffic Sign Recognition with GTSRB, Tested in CARLA

A deep learning system that finds traffic signs in a road camera picture, names them, and announces each one once. It was trained on photographs of real German signs, then tested by driving in the CARLA simulator, in clear weather, rain and at night.

[![The system driving in CARLA on a clear day](report/figures/demo/clear.jpg)](https://drive.google.com/file/d/1sJ7eqG6Bx4WYptDfKAabuXH7_9Qoc9n2/view)

**[Watch the demo video (3:36 min)](https://drive.google.com/file/d/1sJ7eqG6Bx4WYptDfKAabuXH7_9Qoc9n2/view)** · [Results](#results) · [What we solved](#what-we-solved) · [Limitations](#limitations) · [Quick start](#quick-start) · [Report](#report)

| | |
|---|---|
| **99.5%** | of the GTSRB test photographs are named correctly |
| **94.7%** | of the signs on real road pictures are found **and** read correctly (GTSDB) |
| **97.0%** | of the signs in CARLA Town01, a town no model had seen, against 54.9% before our CARLA training |
| **62 FPS** | on a laptop GPU, tracker included, simulator not included |

## How it works

```mermaid
flowchart LR
    A[Camera frame] --> B[Detector<br/>YOLO11n, 1280 px<br/>one class: sign]
    B --> C[Crop<br/>10% margin]
    C --> D[Classifier<br/>SmallCNN, 823k parameters<br/>43 GTSRB classes]
    D --> E[Tracker<br/>votes over 11 frames]
    E --> F[Announcement<br/>once per sign]
```

- **Two models instead of one.** The detector only learns where a sign is, because there are few labeled road pictures. The classifier learns what it says, from a much larger set of sign photographs.
- **Silence is allowed.** A sign is announced only if the classifier is at least 50% sure.
- **Memory.** The tracker follows a sign over several frames, so it is not announced again in every picture.

## Demo

Three drives with the final models, in two towns that were not used for training. **[Watch the full video](https://drive.google.com/file/d/1sJ7eqG6Bx4WYptDfKAabuXH7_9Qoc9n2/view)**

| Heavy rain, Town01 | Night, Town15 |
|---|---|
| ![Speed limit 30 read in heavy rain](report/figures/demo/rain.jpg) | ![Speed limit 30 plate read at night](report/figures/demo/night.jpg) |

| Drive | Signs passed | Read correctly | Missed | Wrong announcements |
|---|---|---|---|---|
| Town15, clear day | 4 | 4 | 0 | 2 |
| Town01, heavy rain | 4 | 4 | 0 | 1 |
| Town15, night | 8 | 8 | 0 | 0 |
| **All** | **16** | **16** | **0** | **3** |

Counted by eye. The routes were chosen because they pass many signs, so this is a demonstration. The measurement is the final test below. The three wrong announcements are shown in the video with captions, and explained under [Limitations](#limitations).

## Results

**Final test.** Run once, with all models and settings fixed and the [plan](report/m3_final_test_plan.md) written before. "Before" is the system trained only on real photographs. "After" is the final system.

![Final test: signs found, and signs found and read correctly, before and after the CARLA training](report/figures/m3_final_test.png)

| Signs found **and** read correctly | Signs | Before | After |
|---|---|---|---|
| CARLA Town01 | 133 | 54.9% | **97.0%** |
| CARLA Town15 | 274 | 50.0% | **73.0%** |
| Town15 without speed limit 50 (see [Limitations](#limitations)) | 203 | 67.5% | 98.5% |
| Real road pictures, GTSDB (not a blind test: it helped to choose the detector) | 360 | 92.8% | **94.7%** |

In CARLA, signs of at least 16 pixels are counted. Training on CARLA did not reduce the result on real pictures.

**Parts of the system**

| Part | Result | Measured on |
|---|---|---|
| Classifier accuracy | 99.53% (59 errors) | GTSRB test set, 12,630 photographs |
| Detector recall | 0.956 | GTSDB, 361 signs |
| Mistakes in the final test | 7 in 500 pictures | Town15 and Town01, checked by eye |
| Speed, detector + classifier + tracker | 16.1 ms = 62 FPS | RTX 3050 Laptop GPU |

<details>
<summary><b>More graphs:</b> confusion matrix and speed</summary>

![Confusion matrix of the final classifier on the GTSRB test set](report/figures/ft_unknown/m1_confusion_test.png)

![Time per stage and per frame](report/figures/m2_speed.png)

</details>

## What we solved

![Four problems, before and after the solution](report/figures/progress.png)

| Problem | Cause | Solution | Result |
|---|---|---|---|
| One sign in four was missed on real roads | The detector had found them, but the threshold of 0.40 threw them away | Threshold 0.10. The classifier filters the false boxes | 72.5% → 93.1% found and read, with the same number of false alarms |
| White rectangular plates in CARLA were invisible | German data has only round speed limits | The detector was trained on CARLA pictures too | 0 → 68 of 68 found |
| After training on CARLA only, the detector forgot real roads | It saw no real pictures any more | CARLA and real pictures mixed in one training | Recall on real pictures 0.490 → 0.956 |
| The classifier failed on half of the CARLA signs | Different drawings and designs | Fine-tuning with CARLA, CURE-TSR and synthetic plates | 53.4% → 97.9% and 43.6% → 99.7% in two towns left out of the training |
| Speed limit 90 was announced as 30 | 90 is not one of the 43 classes, and the model had to choose something | We trained the model to be **unsure** on signs it does not know | 17.1% → 0% wrong announcements |
| The same sign was announced in every picture | Each picture was treated alone | Tracker with voting | Usually one announcement per sign |

**What we tried and did not use.** These results are in the report too.

- **Brightening dark pictures** did not repair a single sign. In CARLA the size of a sign matters, not the weather.
- **A second detector training** found more far signs, but it failed one of the six conditions we had written before the training, so we kept the first one.
- **A larger classifier (ResNet-18)** was not better: 99.48% against 99.73% on validation, with 14 times more parameters.

## Limitations

- **Speed limit 50 is not read in CARLA (0 of 71).** The plates are found, but the classifier is never sure enough, so the system stays silent. It announces no wrong speed. CARLA has this white plate only in the test town among the towns we could use, so we had none to train on. The round European sign is read 22 of 22 times on real pictures.
- **Unknown signs can still be announced.** In the demo a no-stopping sign was announced as "Stop" twice, and a house wall once as another sign. Our solution covers speed limits 40 and 90, not every possible sign.
- **Far and small signs are read late.** Rectangular speed limits more than 20 m away are often missed (29 of 37 found in the three towns used for checking). Under 16 pixels, only 15% of the signs in Town01 were read. The car reads them when it is closer.
- **The tracker sometimes loses a sign** and announces it again.
- **Few different signs.** CARLA repeats the same signs, so the simulator numbers are rough. Town15 was already measured with older models; Town01 was the only completely new town.
- **Speed in the live demo.** The models run at 33 to 36 FPS while CARLA uses the same GPU, but recording in full HD runs at about 5 FPS. The simulator waits for every picture, so the video plays at normal speed.

![A mistake: a no-stopping sign announced as Stop](report/figures/demo/mistake.jpg)

*A mistake from the demo: the round blue and red sign means "no stopping", which is not one of the 43 classes. The system calls it "Stop" with 62%.*

**Next steps:** more realistic speed limit 50 plates for the training, teaching the classifier many more unknown signs, and a tracker that keeps small signs longer.

## Related work

Previous work reports 99.20% accuracy on GTSRB with a small convolutional network [1]. Our classifier reaches 99.53% with a network of similar size. Another system combines a YOLO detector with a GTSRB classifier, as we do, and reports higher results on GTSDB [2]. However, signs outside its training classes receive a random class, and tracking over several frames is left for future work [2]. We address both points. Training with a uniform target reduced the wrong announcements of speed limit 90 from 17.1% to 0%, and a tracker combines the results of several frames. Other unknown signs, such as "no stopping", remain an open problem.

[1] N. Youssouf, "Traffic sign classification using CNN and detection using faster-RCNN and YOLOV4," *Heliyon*, vol. 8, no. 12, e11792, 2022. doi: [10.1016/j.heliyon.2022.e11792](https://doi.org/10.1016/j.heliyon.2022.e11792)

[2] B. Suleiman, "Traffic Sign Detection and Classification for Autonomous Driving," Bachelor thesis, Dept. of Mathematics and Computer Science, Freie Universität Berlin, Germany, 2022. [Online]. Available: [mi.fu-berlin.de](https://www.mi.fu-berlin.de/inf/groups/ag-ki/Theses/Completed-theses/Bachelor-theses/2022/Suleiman/Suleiman_-Bashar_BA.pdf)

## Quick start

You need Python and, for real-time speed, an NVIDIA GPU. You do not need a dataset or CARLA for this part.

**1. Install**

```
git clone https://github.com/Mowelgendy/GTSRB-traffic-sign-recognition-with-CARLA.git
cd GTSRB-traffic-sign-recognition-with-CARLA
pip install -r requirements.txt
```

On Windows this installs PyTorch without GPU support. For an NVIDIA GPU, run this first: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126`

**2. Download the two models** and save them under these names. Weights are never in git.

| Download | Save as |
|---|---|
| [`best_carla_r1.pt`](https://drive.google.com/file/d/1QknWniaR9dduPTYlE4If1w0PTGkrhVI6/view) | `detector/weights/best.pt` |
| [`best_carla_v2.pt`](https://drive.google.com/file/d/17Zoj8auwN_X6AS5GhGvJKjvMmmWoruHi/view) | `classifier/weights/best.pt` |

**3. Check everything with one command**

```
python -m tools.check_setup
```

It must end with `READY`. It also finds a wrong or old model file. To read the signs in your own picture:

```
python -m tools.check_setup --image street.jpg
```

**4. Use it in your own code**

```python
from detector.pipeline import run_pipeline
from detector.track import Tracker

tracker = Tracker()
for frame in frames:                          # RGB pictures, uint8
    out = tracker.update(run_pipeline(frame))
    for a in out.announcements:
        print(a.message)
```

## Live demo in CARLA

This needs CARLA 0.9.16 and its own Python 3.12 environment. See [carla_sim/README.md](carla_sim/README.md) for the installation. Start the simulator, then:

```
python -m tools.check_setup
python -m carla_sim.live_demo --models real --route signs --map Town15 --weather clear --seconds 50
```

The recording is saved in `data/videos/`. [carla_sim/README.md](carla_sim/README.md) also explains how the final video with captions is made.

## Report

**[Read the full report (PDF)](report/GTSRB_CARLA_Report.pdf)**, 24 pages. The chapters below are the working drafts of each member.

| Chapter | By |
|---|---|
| [Related work](report/chapters/related_work.md) | Member 1 |
| [The classifier](report/chapters/m1_classifier.md) | Member 1 |
| [The detector and the pipeline](report/chapters/m2_detector.md) | Member 2 |
| [CARLA: data, tests and demo](report/chapters/m3_carla.md) | Member 3 |

Rules written **before** the results: [blind towns](report/m3_blind_decision_rule.md), [unknown signs](report/m1_unknown_decision_rule.md), [second detector training](report/m2_round2_acceptance_rule.md), [final test](report/m3_final_test_plan.md).

## Folders

| Folder | Content | By |
|---|---|---|
| [`classifier/`](classifier/README.md) | SmallCNN: training, fine-tuning, evaluation | Member 1 |
| [`dataprep/`](dataprep/README.md) | CURE-TSR data and synthetic speed limit plates | Member 1 |
| `preprocess/` | Image enhancement. Tested, did not help, switched off | Member 1 |
| [`detector/`](detector/README.md) | YOLO detector, pipeline, tracker, speed | Member 2 |
| [`carla_sim/`](carla_sim/README.md) | Data collection, tests in CARLA, live demo | Member 3 |
| `common/` | Shared interface: box format, thresholds, class names | All |
| `report/` | Chapters, figures, result tables, rules written before the tests | All |
| `tools/` | Setup check | All |

The README of each folder explains how to repeat each step.

> This is the clean final version (`master`). The branch [`main`](https://github.com/Mowelgendy/GTSRB-traffic-sign-recognition-with-CARLA/tree/main) has the complete history, with the figures and tables of every experiment.

## Data

Datasets are not in git. They are needed only to repeat the training or the tests.

| Data | Used for | Source |
|---|---|---|
| GTSRB | Classifier | [Kaggle](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign) |
| GTSDB | Detector | See [detector/README.md](detector/README.md#data-setup) |
| CURE-TSR | Classifier: blur, rain, darkness | See [dataprep/README.md](dataprep/README.md) |
| `carla_full`, `carla_extra` | Training and tests in CARLA, collected by us | [Shared Drive folder](https://drive.google.com/drive/folders/1KQEfQ0OXF5Id-ErJ451UJvRxITddxqTJ), `Carla data/` |

**How the CARLA towns are used**

| Towns | Role |
|---|---|
| Town04, Town05, Town06, Town07 | Training and validation |
| Town02, Town03, Town10HD | Never trained on. Used to find weaknesses and to check improvements |
| Town15 | Test. Older models were already measured on it |
| Town01 | Test. No model was run on it before the final test |

## Team

| Member | GitHub | Part |
|---|---|---|
| Mohamed Walid ElGendy (Member 1, team leader) | [@Mowelgendy](https://github.com/Mowelgendy) | Classifier, integration, GPU trainings |
| Joudy Ghazal (Member 2) | [@joudighazal](https://github.com/joudighazal) | Detector, pipeline, tracker |
| Hala ElArishy (Member 3) | [@halaelarishyy](https://github.com/halaelarishyy) | CARLA: data, tests, demo |

Deep learning course project, Egypt-Japan University of Science and Technology (E-JUST).
