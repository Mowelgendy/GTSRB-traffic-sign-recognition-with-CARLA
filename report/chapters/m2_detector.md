# The detector and the pipeline

*Member 2 (Joudy Ghazal). Every number names its file; the files are in `report/results/` unless another path is given.*

The system reads traffic signs in two steps. A detector finds the signs in a full camera frame, and a classifier names each one. This chapter covers the detector, the pipeline that joins the two, and the tracker. The models changed during the project, so each section says which ones it used.

| Name in this chapter | File | Trained on |
|---|---|---|
| GTSDB detector | `best_n1280.pt` (M2-04) | GTSDB |
| **Final detector** | **`best_carla_r1.pt`** (M2-07) | GTSDB and CARLA |
| Round 2 detector, not accepted | `best_carla_r2.pt` (M2-12) | GTSDB and more CARLA |
| GTSRB classifier | `best_gtsrb.pt` | GTSRB |
| Earlier CARLA classifier | `best_carla.pt` | GTSRB, then fine-tuned for CARLA |
| **Final classifier** | **`best_carla_v2.pt`** (M1-08) | As above, and learned to reject speed limits 40 and 90 |

## 1. Task and data

The detector was trained on GTSDB, the German Traffic Sign Detection Benchmark. It has 600 training images and 300 test images of real German roads (lists in `detector/splits/`). We kept this official split. The 300 test images are called **GTSDB val** here, because we used them to compare models.

**One class.** GTSDB labels each sign with one of 43 classes, but the detector learns a single class, "sign". With only 600 images, many classes have very few examples, too few to learn both where a sign is and what it says. Naming the sign is left to the classifier, which has the much larger GTSRB dataset.

**Two consequences of the small dataset.** First, there is no third part of GTSDB left for a final test. GTSDB val chose the training epoch, the model and the detection threshold, so the GTSDB results in this chapter are slightly optimistic. Second, with 361 signs in GTSDB val, one sign is worth 0.3 points of recall, so small differences mean little.

**A data problem.** In our copy of GTSDB (from Kaggle), the class numbers of the test images are wrong: they follow the alphabetical order "0", "1", "10", "11" and so on. The detector has one class and is not affected, but every result per sign type would have been wrong. `detector/prepare_gtsdb.py` corrects them.

## 2. Model and experiments

We chose YOLO11n, the smallest YOLO11 model, starting from weights trained on the COCO dataset. A small model suits a small dataset and leaves time for the rest of the pipeline. Six runs tested what matters, all with the same data, seed and 50 epochs. Precision and recall are given at the confidence with the best F1 score (`detector_experiments.csv`, GTSDB val).

| Model and setting | Image size | Precision | Recall | mAP50 | mAP50-95 | CPU ms per image |
|---|---|---|---|---|---|---|
| YOLO11n | 640 | 0.895 | 0.854 | 0.921 | 0.730 | 65 |
| YOLO11n | 960 | 0.951 | 0.878 | 0.957 | 0.814 | 140 |
| YOLO11n | 1280 | 0.921 | 0.909 | 0.956 | 0.824 | 288 |
| YOLO11s (larger model) | 1280 | 0.940 | 0.911 | 0.960 | 0.833 | 719 |
| YOLO11n, no mosaic | 1280 | 0.918 | **0.939** | 0.972 | 0.827 | 244 |
| **YOLO11n, strong augmentation** | 1280 | **0.956** | 0.933 | **0.975** | **0.845** | 235 |

- **Image size matters most.** Signs are small in a full road image. At 640 px the image is shrunk to about half its width, and a distant sign loses the few pixels it has.
- **A larger model did not help.** YOLO11s gained 0.002 in recall and was about 2.5 times slower on the CPU.
- **Stronger augmentation helped.** Larger changes of scale, colour and brightness gave the best result on every measure except recall, where the run without mosaic is ahead by 0.006, about two signs.

**How much is noise?** The 960 px setting was trained twice. Recall was 0.903 in M2-02 (`detector.csv`) and 0.878 here. Differences below about 0.025 are therefore not reliable. The step from 640 to 1280 px is larger than that, but the two best runs cannot be separated by recall. We chose strong augmentation because it was best on the other measures, and because changes in light and size were likely to matter in CARLA.

## 3. Evaluation on GTSDB

This section uses the GTSDB detector on the 300 images of GTSDB val. A box counts as correct if it overlaps the true box with an IoU of at least 0.5. The average precision is 0.973 (`detector_eval.csv`).

![Precision-recall curve and confusion at threshold 0.40](../figures/m2_eval_pr_curve.png)

*Figure 1. GTSDB detector on GTSDB val. The red point is the original threshold of 0.40. Grey numbers are other thresholds.*

The curve is good, but the operating point was not. At the threshold of 0.40, which the team had fixed at the start, precision was 0.993 and recall only 0.737: 95 of 361 signs were missed. Small signs suffered most (`detector_eval.csv`):

| Sign size (square root of the box area) | Signs | Recall at 0.40 |
|---|---|---|
| Under 32 px | 115 | 0.626 |
| 32 to 64 px | 189 | 0.762 |
| Over 64 px | 57 | 0.877 |

For 78 of the 95 it had drawn a correct box with a score between 0.05 and 0.40 (`detector_eval_thresholds.csv`), so the threshold was the problem, not the model. Section 4 returns to this.

![Six missed signs and six false boxes](../figures/m2_eval_failures.png)

*Figure 2. Top: six missed signs at threshold 0.40, chosen at random. Bottom: the six false boxes with the highest scores. Cases are listed in `detector_eval_failures.csv`.*

**Missed signs.** Four of the six examples (M2 to M5) are the upper sign of two on one pole. M1 and M6 are in very dark images.

**False boxes.** Five of the six are real traffic signs that do not belong to the 43 classes, such as a cycle path sign, a curve marker and a "no stopping" sign. Only one, a reflection of the sun, is not a sign at all. The classifier then has to reject the signs it does not know.

## 4. The pipeline and the detection threshold

For each frame, `run_pipeline` keeps every box with a score at or above the detection threshold, cuts it out with a margin of 10% on each side, and classifies all crops of the frame together. The classifier was trained on crops with the same margin, so it sees the same kind of picture in both cases. A result is kept only if its confidence is at least 0.50.

We measured the whole chain on the 235 images of GTSDB val that contain signs, with the GTSDB detector and the earlier CARLA classifier. A sign counts only if it is found **and** named correctly. One sign with a broken label is left out, so there are 360 signs. **Lowering the detection threshold from 0.40 to 0.10 raised the end-to-end rate from 0.725 (261 signs) to 0.931 (335 signs), and false alarms stayed at 0.013 per image, 3 in total** (`m2_pipeline_eval.csv`).

![Threshold sweep and where signs are lost](../figures/m2_pipeline_eval.png)

*Figure 3. Left: end-to-end rate against false alarms for all threshold pairs. Right: where the 360 signs end up. In this figure, "final (best.pt)" is the earlier CARLA classifier, `best_carla.pt`.*

**Why 0.10.** At 0.40, 95 of the 99 lost signs were lost at the detector. A lower threshold recovers most of them, and normally the price is more false alarms. Here there was none, because the classifier works as a second filter: at 0.10 the detector drew 19 false boxes on these images, and the classifier rejected 18 of them (`m2_pipeline_eval_falseboxes.csv`). A false box can still be rejected later, but a sign that the detector drops is lost. For the detector alone, 0.10 also gave the best F1 score of the thresholds we tried, including 0.05 (`detector_eval_thresholds.csv`).

The gain was largest for important signs. Correctly read stop signs went from 6 to 10 of 10, and yield signs from 15 to 29 of 31 (`m2_pipeline_eval_by_class.csv`). The team changed the shared threshold to 0.10. The classification threshold stayed at 0.50: a value of 0.35 gave 2 more correct signs but doubled the false alarms from 3 to 6.

## 5. Tracker and voting

A car sees the same sign in many frames. Without a memory, the system would announce it again and again, and a single wrong frame would become a wrong announcement. The tracker (`detector/track.py`) solves this in three steps:

1. **Match.** A new box joins a track if it overlaps the place where the track is expected. That place is predicted from the track's last movement, because a sign near the edge of the image moves and grows quickly. A track survives five frames without a detection.
2. **Vote.** Each frame adds the classifier's confidence to the class it chose. The class with the highest sum over the last 11 frames wins.
3. **Announce once.** A sign is announced after it was seen in three frames. A later change of class is announced only if the new class has at least twice the votes.

**How it was tested.** We used simulated drives. Each sign comes closer from about 30 m to 6 m, and in every frame it gets a real classifier output for a real CARLA crop from about that distance. The settings were chosen on the training and validation crops with the GTSRB classifier, because the CARLA classifier makes almost no mistakes on crops it was trained on. Each row has 500 simulated drives (`m2_tracker.csv`).

| Classification threshold | Wrong announcements, no voting | Wrong announcements, 11 frames |
|---|---|---|
| 0.30 | 16 | **3** |
| 0.40 | 1 | 0 |
| 0.50 (used) | 0 | 0 |

**What it improves, and what it does not.** Voting removes most wrong announcements when wrong classes pass the threshold. At 0.50, no wrong class passed in this test, so voting had nothing to correct. There, the tracker's value is announcing each sign once and bridging missed frames. On the Town15 crops, with the earlier CARLA classifier, voting did not help everywhere: at 0.40, eleven frames gave 6 wrong announcements and no voting gave none.

This test was also too easy in one way. It contained only signs that the classifier knows. Later, in towns new to both models, the earlier CARLA classifier read 14 of 82 speed limit 90 signs with a confidence of at least 0.50, although it has no such class. The final classifier does so for 0 of 82 (`m1_unknown_eval.csv`, extra_val). Voting cannot repair a mistake that is the same in every frame; it had to be fixed in the classifier.

## 6. Round 1: training on CARLA

In CARLA the GTSDB detector failed on one kind of sign completely. It found **0 of 68** rectangular, US-style speed limits in CARLA val, while it found 95% or more of the round, octagonal and triangular signs. GTSDB is German and has no such sign. No threshold can fix that, so the detector needed CARLA images in training.

Two versions were trained for 40 epochs, both starting from the GTSDB detector. One saw only CARLA (1,500 frames from Town04 to Town07), the other CARLA together with the 600 GTSDB training images. **Member 1 ran both trainings on his laptop** (RTX 3050), because it has an NVIDIA GPU. All values are at a threshold of 0.10 (`m2_carla_round1.csv`, `m2_carla_round1_breakdown.csv`).

| | GTSDB detector | CARLA only | CARLA and GTSDB |
|---|---|---|---|
| CARLA val: recall | 0.646 | 0.986 | **0.993** |
| CARLA val: rectangular speed limits | 0 / 68 | 68 / 68 | **68 / 68** |
| GTSDB val: recall | 0.945 | **0.490** | **0.956** |
| GTSDB val: precision | 0.939 | 0.656 | 0.910 |

![Recall in CARLA before and after round 1](../figures/m2_carla_round1.png)

*Figure 4. Recall on CARLA val by shape, weather and distance. Grey: GTSDB detector. Blue: CARLA only. Green: CARLA and GTSDB. "Unknown" are signs without a GTSRB class.*

**Why training on CARLA only was rejected.** It learned CARLA just as well, but it forgot the real world: it found only 177 of the 361 signs in GTSDB val, where the GTSDB detector had found 341. This is known as catastrophic forgetting: a network that sees only new images has no reason to keep what it knew. Mixing in the 600 real photos prevented it, and cost nothing in CARLA. The rule for this round allowed a loss of at most 0.02 in GTSDB recall, so the choice was clear. The mixed version is the final detector, `best_carla_r1.pt`. Its small cost is precision on GTSDB, which fell from 0.939 to 0.910.

**These CARLA numbers are optimistic.** CARLA val chose the best epoch, and its frames come from towns that are also in the training data. A fairer test followed in M3-08, on 600 frames from three towns that no detector had seen (**extra_val**: Town02, Town03 and Town10HD). There the final detector found 418 of 432 typed signs of at least 16 px, a recall of 0.968 (`m2_carla_round2.csv`). "Typed" means that CARLA knows what the sign is. Of the 14 missed signs, 8 were rectangular speed limits and 6 were round speed limit 90 signs (`m2_carla_round2_breakdown.csv`). All 14 were 20 to 30 m away.

## 7. Round 2: distant signs, not accepted

Round 2 tried to close this gap with 1,200 more CARLA frames that contain more distant signs. Direction boards, one-way arrows and other plates without a CARLA type were removed from the labels, because the classifier has no class for them. Member 1 again ran the training on his laptop. It took 94 minutes (`m2_carla_round2_runs.csv`).

**The rule came first.** We wrote down six conditions and committed them before the training (`report/m2_round2_acceptance_rule.md`). Otherwise it is easy to decide afterwards which results count. Round 2 had to pass all six (`m2_carla_round2.csv`):

| Condition | Round 1 | Round 2 | Needed | Passed |
|---|---|---|---|---|
| extra_val: typed signs, 16 px or more | 418 / 432 | 426 / 432 | more than round 1 | yes |
| **extra_val: rectangles, 16 px or more** | 29 / 37 | **31 / 37** | **34** | **no** |
| extra_val: typed signs at 20 to 30 m | 132 / 146 | 140 / 146 | more than round 1 | yes |
| CARLA val: typed signs | 281 / 282 | 281 / 282 | at most 0.01 lower | yes |
| GTSDB val: all signs | 345 / 361 | 341 / 361 | at most 0.02 lower | yes |
| extra_val: false alarms on 600 frames | 31 | 34 | at most 0.02 per image more | yes |

Round 2 passed five conditions and failed one, so **round 1 stayed the final detector**. The decision was not easy, because round 2 is better on several lines: it found all six missed speed limit 90 signs. But distant rectangles were the main reason for the round, and it found only two more of them.

**False alarms, checked by eye.** If detections on plates without a type are counted too, false alarms rose from 35 to 44. Of the 13 new ones, 6 are real yield signs that were read correctly but have no type in CARLA, 4 are speed limit 90 signs read as 30, and 3 are the backs of stop signs. Real mistakes rose from 16 to 19 (`m2_carla_round2_false_alarms.csv`, and `carla_sim/blind_review.csv` for round 1). These numbers use the earlier CARLA classifier; the final one was trained to reject speed limits 40 and 90.

## 8. Speed

**The final pipeline with the tracker needs 16.1 ms per frame, or 62 frames per second, on an NVIDIA RTX 3050 Laptop GPU.** Member 1 measured this on his laptop, with the final detector and the final classifier, on 300 frames of extra_val passed three times (`m2_speed.csv`).

![Time per stage and per frame](../figures/m2_speed.png)

*Figure 5. Left: mean time per stage. Right: total time of all 900 measured frames.*

The detector takes 93% of the time, the classifier 1.1 ms and the tracker 0.04 ms. Any further gain in speed has to come from the detector.

**Not included** are reading images from disk, the CARLA simulator, and drawing and saving the video. The live demo is therefore slower. Without a GPU the pipeline is not real-time: on a laptop CPU (Intel i7-1355U), an earlier measurement gave 230 ms per image, about 4 frames per second (`m2_pipeline_eval_speed.csv`; GTSDB detector, earlier CARLA classifier, no tracker).

## 9. Limits

- **Distant rectangular signs.** The final detector misses 8 of 37 rectangular speed limits in extra_val, all 20 to 30 m away. Every typed sign of at least 16 px that was closer than 20 m was found.
- **Few physical signs.** The 37 rectangles are repeated views of only 5 signs in one town (`carla_sim/README.md`). The rates 0.784 and 0.838 are rough, and another town could give another answer.
- **extra_val is no longer blind.** Its gaps led to round 2, and it helped to choose the epoch of round 2. It was a blind test only for round 1.
- **Town15 is not a fresh test either.** It was already measured in M3-07 with older models: the GTSDB detector found 148 of 274 signs there (`sim_to_real.csv`), and Member 1 compared classifiers on its crops. The tracker was also reported on them once. **Only Town01 was never opened before the final test.**
- **Simulated drives are not real drives.** The tracker was tuned on simulated sequences with random misses. In a real drive, misses come in groups, for example behind a tree.

## 10. Final numbers in CARLA

The final test (M3-12) was run once by Member 3, with a plan committed before it (`report/m3_final_test_plan.md`). It uses the final detector `best_carla_r1.pt` and the final classifier `best_carla_v2.pt`, with thresholds 0.10 and 0.50. Only signs of at least 16 px count (`m3_final_test_summary.csv`, run A).

| Test | Status of the town | Signs | Detector recall | End-to-end rate | False alarms per image |
|---|---|---|---|---|---|
| Town01 (extra_test) | never opened before | 133 | **0.977** | **0.970** | 0.050 |
| Town15 (carla_full test) | measured before with older models | 274 | **0.985** | **0.730** | 0.330 |

**The detector works in both towns.** It missed 3 signs in Town01 and 4 in Town15, all of them speed limits 20 to 30 m away. In Town15 the GTSDB detector had found only 148 of the 274 signs (run B).

**Why Town15 is lower.** The loss comes from one class, the rectangular speed limit 50. The detector finds 69 of these 71 signs, but the classifier reads none of them: its confidence always stays below 0.50, so the pipeline says nothing (`m3_final_test_results.csv`). No CARLA images of this sign were available for training. The other 203 signs in Town15 are read correctly 200 times. This explains the result but does not replace it: the end-to-end rate in Town15 is 0.730.

**False alarms.** Most are real signs that have no label in CARLA. Checked by eye, only 1 of the 10 in Town01 and 6 of the 99 in Town15 are real mistakes (`m3_final_test_false_alarms.csv`).

**Round 2, comparison only (run D).** With the round 2 detector, recall is 0.985 in Town01 and 1.000 in Town15, but the choice of round 1 was made before this test and does not change.
