# M1-08 decision rule (written before any training)

Written on 23 December 2026, before any model of M1-08 is trained. It is committed on its own,
before the results.

**Problem.** In M3-08 (#41), 11 of 76 plates of speed limit 90 found by the detector were read as
speed limit 30 (14.5%; limit 5%), with confidence 0.50 to 0.85, 8 of them at night. Speed limits
40 and 90 are not GTSRB classes, so the pipeline should stay silent on them.

**Method.** `classifier/finetune.py` with the same recipe as `ft_carla_cure_synth` (same start
weights, data, seed 42, 10 epochs, `--p-blur 0 --p-small 0`), plus the crops of speed limits 40
and 90 of `carla_extra` extra_train (16 px or more, with a GTSRB-free class). For these crops the
target is uniform over the 43 classes, so the model learns to be unsure. No new class is added and
`common/` is not changed. Loss = normal loss on the known crops + 1.0 x uniform loss on the unknown
crops. The plates without a type are not used.

**Held out.** All crops of Town05 (43 of speed limit 40 and 15 of 90) are held out and never
trained on. They are the only check of speed limit 40.

**Epoch.** Chosen as before: the best mean validation score among the epochs with GTSRB val at
0.99 or more. extra_val and the held-out town are not used to choose it.

**Accepted if all of these hold** (classifier alone, on the crops of the label boxes, 16 px or more):
1. extra_val, speed limits 40 and 90: fewer than 5% read as a GTSRB class with confidence 0.50 or more.
2. Held-out Town05, speed limits 40 and 90: fewer than 10% (58 crops, so a rough check).
3. extra_val, signs with a GTSRB class (30, 60, stop): the reading rate (right class, confidence
   0.50 or more) is not more than 0.01 below the current model on the same crops, and no class
   (30 round, 30 rectangle, 60, stop) is more than 0.03 below its current value.
4. carla_full val: the reading rate is within 0.01 of the current 0.984.
5. GTSRB val stays at 0.99 or more.

**If it fails.** One more run is allowed with the weight of the unknown crops set to 3.0. Both runs
are reported. If that fails too, `best_carla` stays final and the gap is written as a limitation.

**Not opened.** extra_test (Town01), carla_full test (Town15), the GTSRB test set.

**Comparison.** The current model is measured with the same script on the same crops, so the numbers
are comparable. The pipeline number (detector + classifier) comes from the re-measure after M2-12.
