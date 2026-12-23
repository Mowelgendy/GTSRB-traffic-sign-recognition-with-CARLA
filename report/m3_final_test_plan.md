# M3-12 final test plan (written before the test)

Written on 23 December 2026 and committed alone, before any model of this test was run on Town15 or
Town01. These are the final numbers of the report. **A is the final result, whatever B, C and D show.**
Nothing is trained, no threshold is changed and no other model is chosen after this test.

## Runs

| Run | Detector | Classifier | Role |
|---|---|---|---|
| **A** | round 1 (`best_carla_r1.pt`) | `best_carla_v2.pt` | **Final result** |
| B | `best_n1280.pt` | `best_gtsrb.pt` | Before any CARLA training |
| C | round 1 | `best_carla.pt` | Effect of M1-08, and speed limit 50 before and after |
| D | round 2 (`best_carla_r2.pt`) | `best_carla_v2.pt` | Comparison only |

| File | md5 |
|---|---|
| `best_carla_r1.pt` | `2e3609a303cd8010901f325a0d818cc9` |
| `best_n1280.pt` | `747c6d7075fd54bee6b5d65d070c4dbd` |
| `best_carla_r2.pt` | `2d7ea7b8acbb53cebb5f6faf61d0d61a` |
| `best_carla_v2.pt` | `6e317ca80ae05ce30b6fd11365a3cf73` |
| `best_carla.pt` | `52956d1dd301c16476a051d5d22d4479` |
| `best_gtsrb.pt` | `85543bf6381b9d76533a50900ef12adf` |

Thresholds 0.10 (detection) and 0.50 (classification), enhancement off, for all runs.

## Data

| Set | Frames | Runs | Role |
|---|---|---|---|
| Town15 (`carla_full` test) | 300 | A, B, C, D | final test |
| Town01 (`carla_extra` extra_test) | 200 | A, B, C, D | final test |
| GTSDB val (real photos) | 235 images with signs | A, B | comparison of real photos with CARLA |

The towns are reported separately and never averaged.

## Counting rules (as M3-08)

- A pipeline box matches the free label box with the highest IoU of 0.5 or more, highest detector
  score first.
- **Detector recall** = found / label boxes of a GTSRB class. **Classifier accuracy** = found and read
  correctly with confidence 0.50 or more / found. **End-to-end** = correct / label boxes.
- **False alarm** = a pipeline output that is not a correct reading: on the background, a wrong class,
  or any class on a sign that is not in GTSRB. Given per frame, as a raw number for every run. For
  run A every false alarm is also looked at, and the real mistakes are counted separately.
- The headline counts label boxes of 16 px or more. Results per class, shape, weather and distance.
- GTSDB val is counted as in M2-06: the 235 images with signs, all sizes, 360 signs; the one box with
  a broken label is left out.

On their own lines, not in the headline:

- speed limit 50 (runs A and C; it is also in the Town15 headline, as a GTSRB class);
- speed limits 40 and 90 read as a sign;
- plates without a type;
- signs under 16 px.

Physical signs: the number of visible signs of the type in the town, and the number of times the car
drove towards one in these frames.

## What the data cannot show (known from the labels, before the test)

- **Town15** has no label boxes under 16 px, no speed limits 40 or 90 and no labeled plates without a
  type. Its speed limits are all rectangles: 30 (52 boxes) and 50 (71 boxes, about 10 physical signs).
- **Town01** has round speed limits 30, 60 and 90 only: no 40, 50, stop, yield or rectangles.
- Town15 has real signs without a label. In M3-07, 84 of 102 false alarms there were roundabout and
  bumpy road signs, so its raw false-alarm number will look worse than it is.

## To write openly

- Town15 was already measured with older models (M3-07 and classifier comparisons), and the synthetic
  plates were added because of speed limit 50 there. It was never used for training.
- Town01 was never run with any model, but it has only round speed limits 30, 60 and 90.
- GTSDB val helped to choose the detector, so it is not a blind test.

## Run once

`python -m carla_sim.final_test` runs each model pair once per set and records it in
`report/results/m3_final_test_runs.csv`. The outputs are saved: starting the script again only rebuilds
the tables from them. The code is tested on extra_val and with dummy models, never on the test towns.
If it crashes, only the crash is fixed, and it is written in `carla_sim/README.md`.
