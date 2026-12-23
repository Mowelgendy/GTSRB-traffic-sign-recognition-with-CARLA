# Traffic sign recognition with GTSRB, tested in the CARLA simulator

The program looks at a camera picture of a road, finds the traffic signs and says what they mean. It was trained on photographs of real German signs and then tested in CARLA, a driving simulator, to see how well it works in a world it does not know.

Deep learning course project, group of three.

```
camera frame  ->  detector          ->  crop    ->  classifier           ->  tracker           ->  announcement
                  (YOLO11n,             (10%        (SmallCNN,               (votes over           (once per sign)
                  one class: sign)      margin)     43 GTSRB classes)        several frames)
```

A sign is announced only if the classifier is at least 50% sure. Signs that the classifier does not know should stay silent.

## Results

Final models: detector `best_carla_r1.pt`, classifier `best_carla_v2.pt`.

| What | Result | Measured on |
|---|---|---|
| Classifier accuracy | 99.53% | GTSRB test set, 12,630 real photographs |
| Detector recall | 0.956 | GTSDB, 361 signs on real roads (also used to choose the model) |
| Signs found **and** read correctly | 0.969 | CARLA, three towns that no model was trained on, signs of 16 px or more |
| Announcements that were wrong | 5 on 600 frames | The same three towns, checked by eye |
| Speed with the tracker | 62 frames per second | NVIDIA RTX 3050 Laptop GPU, without the simulator |

**Final test.** Run once, with all models and thresholds fixed and the plan written before. "Before" is the system trained only on real photographs, "after" is the final system.

| Signs found **and** read correctly | Signs | Before | After |
|---|---|---|---|
| CARLA, Town01 | 133 | 54.9% | **97.0%** |
| CARLA, Town15 | 274 | 50.0% | **73.0%** |
| Town15 without speed limit 50 | 203 | 67.5% | 98.5% |
| Real photographs, GTSDB (not a blind test) | 360 | 92.8% | **94.7%** |

![Final test](report/figures/m3_final_test.png)

**Known limits**

- **Speed limit 50 is not read in CARLA (0 of 71).** CARLA has this sign as a white rectangular plate, and only in Town15 among the towns we could use, so there was none to train on. The system finds the plates but stays silent; it does not announce a wrong speed. The round European sign is read 22 of 22 times on real photographs.
- Rectangular speed limits more than 20 m away are often missed, and read later when the car is closer.
- CARLA has few different physical signs, so the simulator numbers are rough.

The details are in the report chapters: [classifier](report/chapters/m1_classifier.md), [detector and pipeline](report/chapters/m2_detector.md), and CARLA (in progress).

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
python -m carla_sim.live_demo --models real
```

The video is saved in `data/videos/`.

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

Every result table is in `report/results/`, and the README of each folder explains how to repeat each step.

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
| Member 1, team leader | [@Mowelgendy](https://github.com/Mowelgendy) | Classifier, integration, GPU trainings |
| Member 2 | [@joudighazal](https://github.com/joudighazal) | Detector, pipeline, tracker |
| Member 3 | [@halaelarishyy](https://github.com/halaelarishyy) | CARLA |
