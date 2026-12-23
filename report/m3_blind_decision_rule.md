# M3-08 decision rule (written before any extra_val number was computed)

Written on 23 December 2026, before `carla_sim/blind_eval.py` was run on real models. It is
committed on its own, before the results, so the order can be checked in git.

**What is measured.** The current pipeline on the 600 extra_val frames of `carla_extra` (Town02,
Town03, Town10HD: towns no model has trained on). Two detectors (the baseline `best_n1280.pt` and
the round-1 detector `best_carla_r1.pt`), each with two classifiers (`best_carla.pt` and
`best_gtsrb.pt`), at the deployed thresholds: detection 0.10, classification 0.50. No threshold
is chosen on extra_val. extra_test (Town01) and carla_full test (Town15) are not opened.

**Which rows decide.** The decision is made on the current pipeline: the round-1 detector with
`best_carla.pt`. The baseline detector and `best_gtsrb.pt` rows are for comparison only.

**Headline.** Only label boxes 16 px wide or more count, as in carla_full. Boxes of 8 to 15 px
are reported on their own line and never create a gap by themselves; for them we report the
numbers and how far away such signs are.

**Detector gap → second detector round (M2-12).** A group of label boxes of 16 px or more
(by shape, by sign type, by weather or by distance) with at least 30 boxes and a detector
recall below 0.90. Sign types: speed limits 30, 60, 90 (and 40 where present), stop, yield, and
plates without a CARLA type. Speed limits 40 and 90 count as "not in GTSRB" for the classifier
but are signs the detector must find.

**Classifier gap → classifier retrain (M1-08).** Either:
- a GTSRB class (speed limits per shape, stop, yield) with at least 30 found boxes of 16 px or
  more and an accuracy on the found boxes below 0.95; or
- at least 5% of the unknown plates (speed limits 40 and 90, 16 px or more, found by the
  detector) read as a GTSRB class with a confidence of 0.50 or more (a wrong announcement).

**Counting rules** (as in M3-07): a detection matches the unmatched label box with the highest
IoU of 0.5 or more, highest detector score first. Detector recall = found / label boxes.
Classifier accuracy on found boxes = found and read correctly with confidence 0.50 or more /
found. End-to-end rate = correct / label boxes with a GTSRB class. False alarm = a pipeline
output (score 0.10 or more, confidence 0.50 or more) that is not a correct reading: background,
wrong class on a GTSRB sign, or any class on a sign that is not in GTSRB.

**Output.** `report/results/m3_blind_gaps.csv` lists every gap found with this rule, or one
"no gap" row, for Member 1 and Member 2.
