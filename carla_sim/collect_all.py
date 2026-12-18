"""Collect the full CARLA dataset: every planned run of collect.py, one after another (issue M3-04).

Start the CARLA server first, then run from the repository root:

    python -m carla_sim.collect_all --dry-run      # show the plan, collect nothing
    python -m carla_sim.collect_all                # collect everything
    python -m carla_sim.collect_all --split test   # only the test runs

If a run stops (CARLA froze or crashed), restart CARLA and run the same command again.
Finished runs are skipped and a stopped run continues where it stopped, because collect.py
continues a run that already has frames. Nothing is ever deleted.

Plan (5 weathers in every split, splits by run, never by frame):
- train: Town04, Town05, Town06, Town07. Most signs, all three shapes, stop and yield.
- val:   Town04, Town05, Town07, with other seeds than train, so other routes.
- test:  Town15 only. A town that is never seen in train or val. The only town with speed
         limit 50 (GTSRB class 2), so class 2 is a "never seen in CARLA" check.

All runs use --balance (every type and shape gets its turn) and --label-untyped (signs without
a CARLA type get a detector label). Dusk switches the car lights on. Night uses the setting
chosen by Member 1 (setting C): headlights, high beams and camera exposure +4.

Every seed is written in the plan, so the same plan can be run again. CARLA itself does not
repeat frames exactly (the physics differ slightly between two runs with the same seed).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from carla_sim.collect import DEFAULT_OUT

WEATHERS = ["clear", "cloudy", "rain", "dusk", "night"]
WEATHER_OPTIONS = {"dusk": ["--headlights"], "night": ["--headlights", "--high-beams", "--exposure", "4"]}
ALWAYS = ["--balance", "--label-untyped"]

# split: (towns, frames per run, first seed)
SPLITS = {
    "train": (["Town04", "Town05", "Town06", "Town07"], 75, 1000),
    "val": (["Town04", "Town05", "Town07"], 20, 2000),
    "test": (["Town15"], 60, 3000),
}


FULL_README = """# CARLA traffic sign dataset, full version (M3-04)

Collected with `carla_sim/collect_all.py` in CARLA 0.9.16 with the additional maps (simulated images,
automatic labels). Unzip it into `data/`, so that this file is `data/carla_full/README.md`.

| Path | Content |
|---|---|
| `images/<split>/*.png` | RGB frames, 1280 x 720, camera at the front of the car, 90 degree field of view |
| `labels/<split>/*.txt` | YOLO labels, same name as the image. One line per sign: `0 cx cy w h`, divided by image width and height. Empty file: no sign |
| `crops/<gtsrb_id>/*.png` | Sign crops with 10% margin. The folder name is the GTSRB class id |
| `frames.csv` | `image,run_id,map,weather,split` |
| `crops_index.csv` | `crop_path,image,class_id,distance_m,weather,box_x,box_y,box_w,box_h`. Box in pixels, without margin, origin top-left |
| `crops_extra.csv` | `crop_path,type_id,shape,visible_fraction`. `shape` is round, rectangle, octagon or triangle |
| `data_carla.yaml` | For YOLO training: `data=data/carla_full/data_carla.yaml` |

All paths in the CSV files start from this folder.

Splits, by driving run (`run_id`), never by frame:

- train: Town04, Town05, Town06, Town07
- val: Town04, Town05, Town07, other runs
- test: Town15 only, a town that is in no other split

Weather (column `weather`): clear, cloudy, rain, dusk, night. Night frames were taken with headlights,
high beams and a brighter camera (exposure +4).

Good to know:

- The detector has one class, `sign` (id 0). Every visible sign plate has a box, also speed limits 40 and
  90 and plates without a CARLA type (mostly small arrow plates). Those have no crop.
- Crops only for GTSRB classes 1, 2, 3, 13 and 14. Class 2 (speed limit 50) is in test only.
- `shape` = rectangle marks US speed limit signs (white rectangle with the text SPEED LIMIT). They carry the
  same class id as the round German-style ones. Test has only rectangular speed limits.
- Stop signs are red octagons. Yield signs are red-bordered triangles; one sign (Town10HD, not used) has
  the word YIELD.
- A sign is labeled if it is 5 to 60 m ahead, faces the camera, is at least 16 pixels wide and is not
  hidden. Smaller signs and backs of signs are visible in some frames without a label.
- Train only on `train`. `test` is for the final results.
"""


def plan(out: Path) -> list[dict]:
    """Every run: split, map, weather, seed, frames and the full collect.py arguments."""
    runs = []
    for split, (towns, frames, first_seed) in SPLITS.items():
        for t, town in enumerate(towns):
            for w, weather in enumerate(WEATHERS):
                seed = first_seed + 10 * t + w
                args = ["--map", town, "--frames", str(frames), "--weather", weather, "--seed", str(seed),
                        "--split", split, "--out", str(out), *ALWAYS, *WEATHER_OPTIONS.get(weather, [])]
                runs.append({"split": split, "map": town, "weather": weather, "seed": seed, "frames": frames,
                             "args": args})
    return runs


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT.parent / "carla_full",
                    help="output folder (default: data/carla_full)")
    ap.add_argument("--split", choices=list(SPLITS), help="only the runs of this split")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and the commands, collect nothing")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    runs = [r for r in plan(args.out) if args.split in (None, r["split"])]
    total = sum(r["frames"] for r in runs)
    print(f"{len(runs)} runs, {total} frames, output {args.out}")
    for split in SPLITS:
        part = [r for r in runs if r["split"] == split]
        if part:
            print(f"  {split:5} {len(part):3d} runs {sum(r['frames'] for r in part):5d} frames   "
                  f"towns: {', '.join(dict.fromkeys(r['map'] for r in part))}")
    if args.dry_run:
        for r in runs:
            print("python -m carla_sim.collect " + " ".join(r["args"]))
        return

    for number, run in enumerate(runs, start=1):
        print(f"\n===== run {number}/{len(runs)}: {run['split']} {run['map']} {run['weather']} seed {run['seed']}",
              flush=True)
        result = subprocess.run([sys.executable, "-m", "carla_sim.collect", *run["args"]])
        if result.returncode != 0:
            sys.exit(f"\nRun {number} stopped. Restart CARLA and run the same command again: "
                     "finished runs are skipped.")

    (args.out / "README.md").write_text(FULL_README, encoding="utf-8", newline="\n")
    print("\n===== all runs done, checking the dataset", flush=True)
    check = subprocess.run([sys.executable, "-m", "carla_sim.check_dataset", "--data", str(args.out)])
    sys.exit(check.returncode)


if __name__ == "__main__":
    main()
