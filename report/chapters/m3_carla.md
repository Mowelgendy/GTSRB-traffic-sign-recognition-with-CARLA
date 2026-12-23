# CARLA: data, tests and demo

*Member 3 (Hala ElArishy). Every number names its file; the files are in `report/results/` unless another path is given.*

This chapter covers the simulator part of the project: collecting labeled images in CARLA, testing the detector and the classifier on them at four points in time, and the live demo. The models changed along the way, so these are the names used here.

| Name in this chapter | File | Trained on |
|---|---|---|
| GTSDB detector | `best_n1280.pt` | GTSDB (real photos) |
| **Final detector** | **`best_carla_r1.pt`** | GTSDB and CARLA |
| Round 2 detector, not accepted | `best_carla_r2.pt` | GTSDB and more CARLA |
| GTSRB classifier | `best_gtsrb.pt` | GTSRB (real photos) |
| Earlier CARLA classifier | `best_carla.pt` | As above, then fine-tuned for CARLA |
| **Final classifier** | **`best_carla_v2.pt`** | As above, and learned to stay unsure on speed limits 40 and 90 |

Three words appear in most tables. *Recall* is the share of signs that the detector finds. The *end-to-end rate* is the share of signs that are found **and** read correctly. A *false alarm* is anything the pipeline announces that does not match a label.

## 1. Why a simulator

GTSRB and GTSDB are collections of separate photos. They cannot show what happens when a car drives towards a sign. CARLA 0.9.16 gives us a car, a camera and whole towns, and we can choose the weather and the time of day. It also knows where every sign is, so the labels can be made automatically.

It leaves things out, too. Our camera images have no dirt and no real sensor noise. The signs of one type look almost identical everywhere, while real signs are bent, faded or covered with stickers. And CARLA has only a handful of sign types. A good result here is not proof that the system would work on a German road, which is why the final test also includes real photos.

None of us had used CARLA before, and for me learning it was the hardest part of the project. Often the problem was not our code but the simulator: a town that did not load, or a server that stopped answering and had to be closed and started again. The other big problem was the large maps (section 3).

## 2. Signs in CARLA

The first task was to find out which signs exist. The list that CARLA gives is misleading, because many of its sign objects are invisible markers on the road with no plate. In the first six towns only 8 of the 64 stop objects and 1 of the 5 yield objects had a visible sign (`carla_sim/README.md`). We therefore counted only visible plates (`carla_sim/sign_visibility.csv`) and looked at photos of them.

![Examples of CARLA signs](../figures/m3_signs.png)

*Figure 1. Signs of CARLA, cut from our own frames. Top: nearly the same design as in GTSRB. Middle: GTSRB has the class, but only as a round sign. Bottom: GTSRB has no class for them.*

Only 5 of the 43 GTSRB classes have a labeled sign in CARLA: speed limits 30, 50 and 60, yield and stop. Even these do not all match. Speed limits come in two designs, the round European sign and a white rectangular US plate, and both have the same type name in CARLA. For this reason we recorded the shape of every sign and report round and rectangular signs separately.

Two other groups needed a decision:

- **Speed limits 40 and 90** have no class in GTSRB. The detector should find them, because they are signs, but the correct answer of the classifier is silence.
- **Plates without a type**, such as one-way arrows, are drawn in the town, but CARLA does not say what they are. In Town15 even roundabout and bumpy road signs have no type and no label, although GTSRB has a class for both. This makes the false alarms in Town15 look much worse than they are (section 7).

Speed limit 50 is a special case. Its plate exists only in Town15 and Town13. We looked for a way to place extra signs in other towns, but CARLA has no speed limit, stop or yield signs that can be placed (`carla_sim/sign_blueprints.csv`).

## 3. Collecting the data

**Splitting by town.** The same sign appears in many frames, so with a random split a model could be tested on signs it had already seen. We kept whole towns apart for testing instead. The first dataset is `carla_full` (`m3_dataset_frames.csv`). The second, `carla_extra`, was made later to fill its gaps.

| Set | Towns | Frames | Used for |
|---|---|---|---|
| `carla_full` train | Town04, 05, 06, 07 | 1,500 | Training |
| `carla_full` val | Town04, 05, 07 (other routes) | 300 | Choosing |
| `carla_full` test | **Town15** | 300 | Test |
| `carla_extra` extra_train | Town04, 05, 06, 07 | 1,200 | Round 2 detector, final classifier |
| `carla_extra` extra_val | **Town02, 03, 10HD** | 600 | Blind test of section 5 |
| `carla_extra` extra_test | **Town01** | 200 | Final test only |

The val part of `carla_full` comes from the training towns, so its results are too optimistic.

**Weather.** Each part has the same number of frames in clear, cloudy, rainy, dusk and night conditions. At night, most of our first sign crops were almost black, so we turned on the high beams and made the camera exposure brighter. The signs can now be read, but some look pale and overexposed.

**Automatic labels.** CARLA gives a box around each sign plate. The script matches the box to the nearest sign object to get the type, projects it into the image, and keeps it only if a second camera, which marks every sign pixel, sees at least 30% of it. This removes signs behind trees or cars. In a check by eye of 65 random labels of `carla_full`, 2 were doubtful.

**Counting rules.** We wrote these down early, because three people were going to report numbers on the same data. The classifier is judged only on signs with a GTSRB class, and a class with fewer than 100 examples is called indicative. The main numbers count signs at least 16 pixels wide, which usually means closer than about 30 m; smaller ones have their own line.

**What `carla_extra` added.** It has speed limits 40 and 90 with their own type, small and distant signs, and four new towns. The pilot run was useful because it went wrong: the car always started far from the sign, 56% of the boxes were over 30 m away, and not one speed limit 40 could be read. We changed the plan to two near starts for each far one, and the share of readable crops in Town06 rose from 48% to 72% (`carla_sim/README.md`). In total, `carla_full` has 1,591 sign crops with a GTSRB class and `carla_extra` has 1,575 (`m3_dataset_by_class.csv`, `m3_extra_by_class.csv`).

**The large maps did not work.** Town11, Town12 and Town13 are so big that CARLA loads them in pieces around the car. When our script put the car in front of a sign, that piece was not there yet. In Town11 the car stood on empty grass and no sign ever appeared. We tried two fixes: holding the car still until the ground was loaded, and waiting up to 30 seconds for a road under it. Neither worked. Town13 failed to load in the pilot. Town12 and Town13 have another problem as well, because the number on the plate is not the number in the type name: a "90" shows 55. We gave up on all three, and Town01 took the place of Town11.

This had a price. Town13 was our only chance to get speed limit 50 plates for training without touching the test town, and Town01 has only round speed limits. It has no stop or yield signs and no rectangles.

## 4. Before CARLA training (M3-07)

The first real test used the GTSDB detector, which knew only real German photos. We ran it with two classifiers, at a detection threshold of 0.10 and a classification threshold of 0.35, chosen on CARLA val (`sim_to_real.csv`, `sim_to_real_gtsdb.csv`).

| Data | Classifier | Detector recall | End-to-end rate |
|---|---|---|---|
| GTSDB val, real photos | GTSRB | 0.944 | 0.931 |
| CARLA val (Town04, 05, 07) | GTSRB | 0.705 | 0.539 |
| **Town15** | GTSRB | **0.540** | **0.511** |
| **Town15** | Earlier CARLA | **0.540** | **0.537** |

The same models that read 93% of the signs in real photos read about half of them in Town15. We had expected rain and darkness to be the problem. The main cause was much simpler: **the detector did not find a single rectangular speed limit**, 0 of 68 in CARLA val and 0 of 123 in Town15. Round speed limits, stop and yield signs in val were found at 88% or better. GTSDB has no such plates, so the detector had never learned that a white rectangle can be a traffic sign.

The second cause was in the classifier. In CARLA val, the GTSRB classifier read only 26% of the round speed limit 60 signs, although the detector found all of them. The earlier CARLA classifier read them all. In Town15 this better classifier gained very little, from 0.511 to 0.537, because a sign that is never found cannot be read.

![Failures before CARLA training](../figures/m3_failures_before.png)

*Figure 2. The 12 Town15 frames with the most failures, GTSDB detector and GTSRB classifier. Red: missed. Magenta: counted as a false alarm. Many of the magenta boxes are real roundabout and bumpy road signs, read correctly but not labeled by CARLA.*

Figure 2 also shows why the false-alarm number needs care. In Town15, 84 of the 102 false alarms were real roundabout or bumpy road signs (`sim_to_real_false_alarm_classes.csv`). From then on, the false alarms of the main pipeline were checked by eye and both numbers were reported.

## 5. Towns no model was trained on (M3-08)

The next step was to train the detector on CARLA images (round 1, see the detector chapter). After it, the results on CARLA val were almost perfect. But val shares its towns with the training data. Had the models learned the signs, or only these streets? We tested them on the 600 frames of extra_val: Town02, Town03 and Town10HD.

**The rule was written first.** Before any number existed, we committed a short document that says what counts as a problem (`report/m3_blind_decision_rule.md`). A group of at least 30 signs with a recall under 0.90 is a detector gap. A class read correctly less than 95% of the time is a classifier gap, and so are 5% or more of the found 40 and 90 plates announced as something else. Once you have seen the results, it is tempting to decide that the bad ones do not matter.

| Final detector with the earlier CARLA classifier | Signs | End-to-end rate |
|---|---|---|
| Speed limit 30, round | 125 | 0.992 |
| Speed limit 30, rectangle | 37 | 0.784 |
| Speed limit 60, round | 76 | 0.987 |
| Stop | 112 | 1.000 |
| **All, 16 px or more** | **350** | **0.971** |

*(`m3_blind_pipeline.csv`, thresholds 0.10 and 0.50.)*

So they had learned the signs. The rule still found two real gaps (`m3_blind_gaps.csv`):

1. **Distant rectangles.** The detector missed 8 of the 37, all 21 to 26 m away. Closer ones were all found. The 0.784 is rough, because the 37 boxes show only 5 different signs in one town.
2. **Speed limit 90 announced as 30.** This happened with 11 of the 76 plates that were found, 8 of them at night. It is the most serious mistake of this test: a missed sign is bad, but a wrong speed is worse.

The rule also marked cloudy weather, rain, the 10 to 20 m distance, and plates without a type. The first three were low only because small untyped plates in Town10HD fell into those groups; without them, all three were above 0.96 (`m3_blind_detector.csv`). They stay in the list anyway, because removing them afterwards would defeat the purpose of the rule.

![Failures in the blind towns](../figures/m3_blind_failures.png)

*Figure 3. Failures on extra_val, final detector and earlier CARLA classifier. The first six are random misses, the last six are the most confident wrong readings and false boxes. Four of them are the same kind of error: a speed limit 90 at night, read as 30.*

## 6. After the improvements (M3-13)

Both gaps were given to their owners. For the detector, round 2 was trained, but it did not pass its own rule, so round 1 stayed (see the detector chapter). For the classifier, Member 1 trained the final version, which learned to be unsure about speed limits 40 and 90. We repeated the measurement on the same 600 frames and the same detected boxes, so the only thing that changed is the classifier (`m3_final_blind_before_after.csv`).

| extra_val, final detector | Earlier CARLA classifier | Final classifier |
|---|---|---|
| End-to-end rate | 0.971 (340 of 350) | 0.969 (339 of 350) |
| **Found 90 plates announced as a sign** | 11 of 76 | **0 of 76** |
| False alarms in 600 frames, raw | 35 | 24 |
| False alarms that are real mistakes, by eye | 16 | **5** |

The dangerous error is gone in these towns, and the cost was one sign, a speed limit 60 in heavy rain whose confidence fell from 0.51 to 0.49. The five real mistakes that remain are a tree trunk, some leaves, a car wheel, a grey plate and the edge of a round sign.

The 76 plates show only 4 different signs, though. And extra_val was no longer a blind test at this point, because the gap had been found there and the new classifier was accepted there.

## 7. Final test (M3-12)

The final test was run once. The plan (`report/m3_final_test_plan.md`) was committed before it, with the models, the thresholds (0.10 and 0.50), the counting rules and the sentence that run A is the final result, whatever the other runs show. We practised with the same code on extra_val first, so that a programming error would not waste the test. Nothing was trained or changed afterwards.

The two test towns do not have the same status:

- **Town15 had been measured before with older models.** The GTSDB detector was tested there in section 4, Member 1 compared classifiers on its crops and added synthetic plates because of speed limit 50 there, and the tracker was reported on those crops once. It was never used for training.
- **No model was run on Town01 before this test.** It is the cleaner test, but also the easier town, because it has only round speed limits.

| Set | Models | Signs | Recall | End-to-end rate |
|---|---|---|---|---|
| **Town01** | **Final (run A)** | 133 | 0.977 | **0.970** |
| | Before CARLA training (run B) | 133 | 0.940 | 0.549 |
| **Town15** | **Final (run A)** | 274 | 0.985 | **0.730** |
| | Before CARLA training (run B) | 274 | 0.540 | 0.500 |
| **GTSDB val, real photos** | **Final (run A)** | 360 | 0.956 | **0.947** |
| | Before CARLA training (run B) | 360 | 0.944 | 0.928 |

*(`m3_final_test_summary.csv`. Run A: `best_carla_r1.pt` and `best_carla_v2.pt`. Run B: `best_n1280.pt` and `best_gtsrb.pt`. CARLA signs of at least 16 px. GTSDB: all sizes.)*

![Final comparison](../figures/m3_final_test.png)

*Figure 4. Before and after CARLA training, on real photos and in the two test towns.*

Training on CARLA helped in both towns, but for different reasons. In Town15 the old detector missed all the rectangles. In Town01 it found 94% of the signs, but the old classifier read only 5 of the 53 speed limit 60 signs (`m3_final_test_results.csv`).

**Real photos.** The results on GTSDB did not get worse. The small gain, from 0.928 to 0.947, is 7 signs, and GTSDB val had already helped to choose the detector and the threshold, so we do not claim that simulator images improve a system for real roads. What we can say is that learning CARLA did not make the system forget them.

**Speed limit 50 is not read at all.** This is the main weakness of the final system. In Town15 the detector finds 69 of these 71 plates, and the pipeline reads 0. The first guess of the classifier is right for 63 of them, but its median confidence is 0.24, and the threshold is 0.50. The system stays silent, so at least it does not announce a wrong speed. We had no real examples of this plate that we were allowed to train on. A second possible cause, a side effect of learning to reject the 40 and 90 plates, is discussed in the classifier chapter. Neither was tested.

The other 203 signs in Town15 are read correctly 200 times. That explains the result but does not replace it: the number for Town15 is 0.730. Lowering the threshold now would raise it, and it would also turn the final test into one more tuning step.

**Speed limit 90.** In Town01, 0 of the 30 plates are announced as another sign. With the earlier CARLA classifier (run C) it was 3 of 30 (`m3_final_test_own_lines.csv`). So the repair from section 6 also holds in a new town.

**False alarms.** Town15 has 99 in 300 frames and Town01 has 10 in 200. Each one was checked by eye. In Town15, 93 are real signs that were read correctly, mostly the roundabout and bumpy road signs again, and 6 are real mistakes. In Town01 it is 9 and 1. Five of the six in Town15 are the same error, a blue path sign for bicycles and pedestrians read as "Ahead only" (`m3_final_test_false_alarms.csv`).

The round 2 detector was tested for comparison only (run D). It is slightly better in both towns (0.737 in Town15, 0.977 in Town01) and finds far more of the smallest signs in Town01, 52 of 59 against 10. It would be easy to switch to it now. But it had failed its own rule, and the plan said that this test would not change the choice.

## 8. Live demo (M3-09)

The demo shows the final models and the tracker during three drives of 50 seconds: Town15 on a clear day, Town01 in heavy rain, and Town15 at night. The video is 3:36 minutes long; the link is in `carla_sim/README.md`. The car drives on autopilot. We chose the routes because they pass many signs, so the counts below are a demonstration and not a measurement.

| Drive | Signs passed | Read correctly | Missed | Wrong announcements |
|---|---|---|---|---|
| Town15, clear day | 4 | 4 | 0 | 2 |
| Town01, heavy rain | 4 | 4 | 0 | 1 |
| Town15, night | 8 | 8 | 0 | 0 |
| **All** | **16** | **16** | **0** | **3** |

*(Counted by eye from the video, signs of at least 16 px with a GTSRB class; `carla_sim/README.md`.)*

![A frame of the demo video](../figures/m3_demo_frame.png)

*Figure 5. A frame of the demo, Town15 on a clear day. The yield sign is correct. The "Stop" on the left is wrong: it is a no-stopping sign, which GTSRB does not have.*

The mistakes in the video were left in and have captions. A no-stopping sign is announced as "Stop" twice, and in the rain a house wall is announced for a moment as "Vehicles over 3.5 tons prohibited". The classifier learned to stay unsure about speed limits 40 and 90, but that does not carry over to every other unknown sign. At night the same kind of sign was correctly ignored, and we do not know exactly why.

The tracker sometimes loses a small sign and announces it again: one roundabout sign was announced four times. The video shows repeats within two seconds only once.

**Speed.** The pipeline with the tracker runs at 33 to 36 frames per second on an RTX 4060 Laptop GPU while CARLA uses the same GPU (`m3_live_fps.csv`). The complete recording runs at only 4.6 to 4.9 frames per second, under our target of 10. Most of that time is spent on rendering in 1080p and writing the video, not on our models. CARLA waits for each frame, so the video plays at normal speed, but the recording was not made in real time.

## 9. Limits

- **Few different signs.** This is the most important limit, because the tables hide it. The 71 speed limit 50 boxes in Town15 come from at most 10 signs and 15 approaches, and the 53 speed limit 60 boxes in Town01 from at most 5 signs and 11 approaches (`m3_final_test_results.csv`). Frames of one approach look alike, so a difference of a few signs means little.
- **Five classes.** Only 5 of the 43 classes have labels in CARLA. For the other 38, the simulator tells us almost nothing.
- **Each test town is one-sided.** Town01 has only round speed limits, and Town15 has only rectangular ones. No test town has both.
- **Speed limit 40 was never tested in a new town.** It exists only in towns that were used for training.
- **Small signs are mostly missed.** The final detector found 21 of 218 signs of 8 to 15 px in extra_val (`m3_blind_detector.csv`). They are typically about 40 m away.
- **CARLA is not fully repeatable.** Two runs with the same settings gave the same signs in the same order, but with slightly different positions. The zip files on the Drive are the reference, not the script.
- **Some checks were made by eye, and only once,** such as the false alarms and the counts of the demo. Another person could judge a few cases differently.

With more time, we would first go back to Town13. If it could be made to load, it would give real speed limit 50 plates for training, and we could find out whether the missing examples are really the reason for the 0 of 71.
