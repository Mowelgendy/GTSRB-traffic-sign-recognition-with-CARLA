"""Collect the supplementary CARLA set: all speed limits, far and small signs (issue M3-11).

Start the CARLA server first, then run from the repository root:

    python -m carla_sim.collect_extra --pilot --dry-run   # the pilot plan
    python -m carla_sim.collect_extra --pilot             # pilot, about 200 frames, for Member 1 to check
    python -m carla_sim.collect_extra                     # the full set (only after Member 1's OK)
    python -m carla_sim.collect_extra --run 36            # only run 36 of the plan (see --dry-run)

If a run stops, restart CARLA and run the same command again: finished runs are skipped.
This set is separate from carla_full and never mixed into its train, val or test.

Splits (one town in one split only, so extra_val and extra_test have other physical signs than
extra_train):
- extra_train: Town04, Town05, Town06, Town07 (the towns of carla_full train and val)
- extra_val:   Town02, Town03, Town10HD (towns the models have never seen, so val is not optimistic)
- extra_test:  Town01 (round signs only). Never used for training or for choosing anything.
Town15 (carla_full test) is not used. Town12 and Town13: their speed limit plates do not match the
type id (US mph plates), so they get no class: in_gtsrb = 0 and the printed number in boxes.csv.
Town11, Town12 and Town13 are NOT collected: they are large maps that CARLA loads piece by piece around
the car. When the car is put down before a sign, that piece is not loaded yet: the car lands on empty
grass and no sign is ever seen, and other cars far away are put to sleep and stop the run ("destroyed
actor"). Two fixes were tried on Town11 (19 December 2026), both with --traffic 0: (1) hold the car
without physics until the ground under it is loaded, (2) wait up to 30 s of real time until the ground
under it is a road. Neither worked, so Town01 replaced Town11 as extra_test. Both fixes stay in
collect.py as the option --large-map. The inventory of these towns is in sign_visibility.csv.

Every run: five weathers, --balance, --label-untyped, --all-types (crops also for 40 and 90),
--boxes-csv, --min-width 8 (boxes under 12 px marked too_small), --far and --far-every 3 (one sign in
three starts 55 to 75 m away, for far signs; the other two start 32 to 38 m away, so every type also
gets near and medium crops; the pilot used --far alone). Dusk: headlights. Night: headlights, high beams, exposure +4 (as carla_full).
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from carla_sim.collect import DEFAULT_OUT

WEATHERS = ["clear", "cloudy", "rain", "dusk", "night"]
WEATHER_OPTIONS = {"dusk": ["--headlights"], "night": ["--headlights", "--high-beams", "--exposure", "4"]}
ALWAYS = ["--balance", "--label-untyped", "--all-types", "--boxes-csv", "--min-width", "8", "--far",
          "--far-every", "3"]  # of each sign type, two signs start near, then one far (55 to 75 m); near (32 to 38 m)
READABLE = 16  # crops of at least this width in pixels count as readable in the table after each run
MPH_TOWNS = {"Town12", "Town13"}
LARGE_MAPS = {"Town11", "Town12", "Town13"}  # loaded piece by piece: wait for the ground, no other cars

# split: (towns, frames per run, first seed)
FULL = {
    "extra_train": (["Town04", "Town05", "Town06", "Town07"], 60, 5000),
    "extra_val": (["Town02", "Town03", "Town10HD"], 40, 6000),
    "extra_test": (["Town01"], 40, 7100),  # Town11 failed to load (large map), see above
}
# pilot: (split, town, weather, frames, seed); own seeds, own folder; same splits as the full set
PILOT = [("extra_train", "Town06", "clear", 40, 4000), ("extra_train", "Town06", "night", 40, 4001),
         ("extra_val", "Town02", "rain", 40, 4002), ("extra_val", "Town02", "dusk", 40, 4003),
         ("extra_train", "Town07", "cloudy", 40, 4005)]

EXTRA_README = """# CARLA supplementary set (M3-11)

Collected with `carla_sim/collect_extra.py` in CARLA 0.9.16 with the additional maps. Unzip it into `data/`,
so that this file is `data/carla_extra/README.md`. It is separate from `carla_full` and never mixed into its
train, val or test.

Same format as carla_full (`images/<split>`, `labels/<split>`, `frames.csv`, `crops_index.csv`,
`crops_extra.csv`, `data_carla.yaml`), with the splits extra_train, extra_val and extra_test, plus:

| Path | Content |
|---|---|
| `boxes.csv` | One row per labeled box: `image,split,weather,map,type_id,class_id,in_gtsrb,shape,printed_number,distance_m,distance_bin,box_x,box_y,box_w,box_h,too_small,visible_fraction,crop_path` |
| `crops/not_in_gtsrb/*.png` | Crops of typed signs without a GTSRB class (speed limits 40 and 90); listed in `boxes.csv` only |

Splits: extra_train = Town04, Town05, Town06, Town07; extra_val = Town02, Town03, Town10HD (never seen by
the models); extra_test = Town01. Each town is in one split only, so the physical
signs differ.

Good to know:

- Of each sign type, two signs are driven to from 32 to 38 m away (near and medium signs), then one from
  55 to 75 m away (far signs), and so on. The pilot started every sign far.
- Labels go down to 8 px wide; `too_small = 1` marks boxes narrower than 12 px (the detector can ignore them).
- `in_gtsrb = 0`: speed limits 40 and 90 and plates without a CARLA type. `printed_number` has the number on
  the plate.
- `crops_index.csv` lists GTSRB crops only, as in carla_full.
- extra_test (Town01) has ROUND signs only (speed limits 30, 60 and 90; no rectangles, no stop, no yield).
  Rectangle results come only from extra_val (Town03) and from carla_full test (Town15).
- Town11, Town12 and Town13 are not in the set: they are large maps that CARLA loads piece by piece, and the
  car landed on empty grass. Two fixes were tried on Town11 (wait without physics until the ground is
  loaded; wait until the ground is a road), neither worked.
- Speed limit 50 is missing: the only real 50 signs are in Town15 (carla_full test), which is not used.
- Speed limit 40 is in extra_train only (the only 40 signs are in Town04 to Town07). extra_val has no yield
  crops (Town10HD's one yield sign was never reached), stop only from the 3 signs of Town10HD, and
  rectangles only from Town03.
- Counts per split, class, shape, weather and distance: `report/results/m3_extra_*.csv` in the repository
  (made by `python -m carla_sim.extra_report`).
- Train only on extra_train. Nothing from extra_test (Town01) is used to train or to choose a threshold;
  it is for the final check of M1-08 and M2-07.
"""


def plan(out: Path, pilot: bool) -> list[dict]:
    runs = []
    if pilot:
        rows = PILOT
    else:
        rows = []
        for split, (towns, frames, first_seed) in FULL.items():
            for t, town in enumerate(towns):
                for w, weather in enumerate(WEATHERS):
                    rows.append((split, town, weather, frames, first_seed + 10 * t + w))
    for split, town, weather, frames, seed in rows:
        args = ["--map", town, "--frames", str(frames), "--weather", weather, "--seed", str(seed), "--split", split,
                "--out", str(out), "--timeout", "900", *ALWAYS, *WEATHER_OPTIONS.get(weather, []),
                *(["--mph-plates"] if town in MPH_TOWNS else []),
                *(["--large-map", "--traffic", "0"] if town in LARGE_MAPS else [])]
        runs.append({"split": split, "map": town, "weather": weather, "seed": seed, "frames": frames, "args": args})
    return runs


def print_readable(out: Path, run: dict) -> None:
    """Crops per sign type and shape of one run: all, and readable (at least READABLE pixels wide)."""
    path = out / "boxes.csv"
    if not path.exists():
        return
    stem = f"{run['map']}_{run['weather']}_s{run['seed']}_"
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if Path(r["image"]).name.startswith(stem) and r["crop_path"]]
    table = defaultdict(lambda: [0, 0])
    for r in rows:
        key = (r["type_id"].replace("traffic.", ""), r["shape"])
        table[key][0] += 1
        table[key][1] += int(r["box_w"]) >= READABLE
    print(f"Crops of this run (readable = at least {READABLE} px wide):")
    print(f"  {'type':16} {'shape':10} {'all':>5} {'readable':>9}")
    for (type_id, shape), (count, readable) in sorted(table.items()):
        print(f"  {type_id:16} {shape:10} {count:5d} {readable:9d}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pilot", action="store_true", help="only the pilot (about 200 frames)")
    ap.add_argument("--out", type=Path, default=None,
                    help="output folder (default: data/carla_extra, or data/carla_extra_pilot with --pilot)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan, collect nothing")
    ap.add_argument("--run", type=int, nargs="+", default=None, metavar="N",
                    help="only these run numbers of the plan (see --dry-run), for example --run 11")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    out = args.out or DEFAULT_OUT.parent / ("carla_extra_pilot" if args.pilot else "carla_extra")
    runs = plan(out, args.pilot)
    print(f"{len(runs)} runs, {sum(r['frames'] for r in runs)} frames, output {out}")
    for split in dict.fromkeys(r["split"] for r in runs):
        part = [r for r in runs if r["split"] == split]
        print(f"  {split:11} {len(part):3d} runs {sum(r['frames'] for r in part):5d} frames   towns: "
              f"{', '.join(dict.fromkeys(r['map'] for r in part))}")
    if args.dry_run:
        for number, r in enumerate(runs, start=1):
            print(f"run {number:2d}: python -m carla_sim.collect " + " ".join(r["args"]))
        return
    chosen = set(args.run or range(1, len(runs) + 1))
    if not chosen <= set(range(1, len(runs) + 1)):
        sys.exit(f"--run: the plan has runs 1 to {len(runs)}")
    for number, run in enumerate(runs, start=1):
        if number not in chosen:
            continue
        print(f"\n===== run {number}/{len(runs)}: {run['split']} {run['map']} {run['weather']} seed {run['seed']}",
              flush=True)
        if subprocess.run([sys.executable, "-m", "carla_sim.collect", *run["args"]]).returncode != 0:
            sys.exit(f"\nRun {number} stopped. Restart CARLA and run the same command again: "
                     "finished runs are skipped.")
        print_readable(out, run)
    if args.run:
        print("\nOnly some runs were collected, so the set is not checked yet.")
        return
    (out / "README.md").write_text(EXTRA_README, encoding="utf-8", newline="\n")
    print("\n===== all runs done, checking the set", flush=True)
    sys.exit(subprocess.run([sys.executable, "-m", "carla_sim.check_dataset", "--data", str(out)]).returncode)


if __name__ == "__main__":
    main()
