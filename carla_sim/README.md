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

The inspection script counts 1 visible yield in Town06, but its photo shows a wall: a wrong match. Town12 and Town13 (very large maps) were not inspected. All speed limits in Town06, Town07, Town11 and Town15 are US rectangles. The yield signs of Town07 and Town15 are red-bordered triangles without text, like the German sign.

Overlapping classes, also filled in `common/class_map.csv`:

| GTSRB id | Name | CARLA type id | Looks like the GTSRB sign? |
|---|---|---|---|
| 1 | Speed limit 30 | `traffic.speed_limit.30` | Yes when round. Some are white US rectangles (see below). |
| 2 | Speed limit 50 | `traffic.speed_limit.50` | No: white US rectangle. Only in Town15 (10 signs). |
| 3 | Speed limit 60 | `traffic.speed_limit.60` | Yes when round. Some are white US rectangles (see below). |
| 13 | Yield | `traffic.yield` | Yes in Town07 and Town15 (triangle without text). The one sign of Town10HD has the word YIELD. |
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

## Planned for later

- More signs, if needed: Town12 and Town13 (very large maps) were not inspected.
- Phase 3: include the US-style signs when the models are fine-tuned on CARLA data, and report round and rectangular signs separately, before and after.

## Known problems

- **The simulator stopped answering.** Once, loading Town01 did not finish within 60 seconds and the script stopped with `time-out of 60000ms while waiting for the simulator`. The next run could not connect at all. The cause was not found. What worked: close CARLA completely (end every `CarlaUE4` process in Task Manager), start it again, wait until the city is visible and rerun the script. Town01 then loaded in 11 seconds. `test_connection.py` now also waits longer, up to `--timeout` seconds (default 240) for the server and again for the map.

- **`collect.py` ended without a message while cleaning up.** The probable cause is destroying cars that the traffic manager still drives. The cars now leave the autopilot first, and all files are written before the clean-up. It did not happen again.

Good to know:

- Start the server before running any script, otherwise the script stops with a time-out error.
- If a script is killed while it runs, the CARLA window can stay frozen, because the server is still waiting for the next tick. Restart the server.

## Data

The CARLA dataset is not in git. The phase 1 sample is `carla_sample_200.zip` in the `Carla data/` folder of the shared Drive. Unzip it into `data/`; the format is described in `data/carla/README.md`. Link: https://drive.google.com/drive/folders/1KQEfQ0OXF5Id-ErJ451UJvRxITddxqTJ?usp=drive_link
