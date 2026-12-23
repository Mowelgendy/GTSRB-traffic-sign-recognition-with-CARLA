# M2-12 acceptance rule (written before the round 2 training)

Written on 23 December 2026, before any round 2 detector was trained. It is committed on its own,
so the order can be checked in git. Agreed by Member 1 and Member 2.

**What is decided.** Whether the round 2 detector (`best_carla_r2.pt`) replaces the round 1 detector
(`best_carla_r1.pt`, md5 `2e3609a303cd8010901f325a0d818cc9`). Round 1 is measured again in the same run,
with the same script and the same counting. Detection threshold 0.10, IoU 0.5, as in M3-08.

## Round 2 is accepted only if all six conditions hold

| # | Data | Measure | Round 1 | Round 2 must reach |
|---|---|---|---|---|
| 1 | extra_val, typed signs of 16 px or more | recall | 418 of 432 (0.968) | above round 1: at least 419 of 432 |
| 2 | extra_val, rectangles of 16 px or more | recall | 29 of 37 (0.784) | at least 0.90: 34 of 37 |
| 3 | extra_val, typed signs of 16 px or more at 20 to 30 m | recall | 132 of 146 (0.904) | above round 1: at least 133 of 146 |
| 4 | carla_full val, typed signs | recall | measured again | at most 0.01 below round 1 |
| 5 | GTSDB val, all signs | recall | 345 of 361 (0.956) | at most 0.02 below round 1: at least 338 of 361 |
| 6 | extra_val, all 600 frames | false alarms per image, end to end with `best_carla.pt` at 0.50 | measured again | at most 0.02 above round 1 |

If one condition fails, round 1 stays. No threshold is changed to make a condition pass.

## Counting

- **Typed signs** are speed limits 30, 40, 60 and 90, stop and yield: every sign with a CARLA type.
- **Untyped plates** (one-way, direction boards, backs of signs and similar) are neutral: a detection on one
  is neither a hit nor a false alarm, for round 1 and round 2 alike. In boxes.csv of `carla_extra` they are
  the boxes with type "untyped". In `carla_full` the type was not saved, so they were found by eye: 143 of the 459 boxes without a GTSRB class in train
  and 3 of the 38 in val, none of them a real yield sign (`detector/round2_untyped_review.csv`).
- Because of this, the false alarms of round 1 are lower than the 35 (0.058 per image) of M3-08: 4 of
  the 35 are on boxes without a type. Both numbers will be reported.
- Boxes of 8 to 15 px are reported on their own and decide nothing. Finding one is never a false alarm
  (announcing it as the wrong sign is, as in M3-08).
- Everything else is as in `report/m3_blind_decision_rule.md`.

## Changes to the rule suggested in the issue, and why

1. "Recall at 20 to 30 m reaches 0.90" is replaced by conditions 2 and 3. Round 1 already has 0.904
   there, so it would have passed without any training. The real gap is the rectangles.
2. Recall on carla_full val counts typed signs only (282 of its 285 boxes; 3 are untyped plates). A detector
   that ignores the 3 plates, as decided, would otherwise lose almost all of the allowed 0.01 for doing what
   was asked.
3. The untyped plates are also removed from the round 2 copy of the carla_full train labels. Otherwise
   round 1's data would keep teaching them. The original dataset is not changed.

## Known limits

- extra_val is no longer blind after this round: it helps to choose the epoch, and the gaps were found on it.
- The 37 rectangles come from only 5 physical signs in one town (Town03), so condition 2 is a rough measure.
- extra_test (Town01) and carla_full test (Town15) are not opened. They are for M3-12.
