"""Collect the supplementary CARLA set: all speed limits, far and small signs (issue M3-11).

Start the CARLA server first, then run from the repository root:

    python -m carla_sim.collect_extra --pilot --dry-run   # the pilot plan
    python -m carla_sim.collect_extra --pilot             # pilot, about 200 frames, for Member 1 to check
    python -m carla_sim.collect_extra                     # the full set (only after Member 1's OK)
    python -m carla_sim.collect_extra --with-town01       # also the second extra_test town

If a run stops, restart CARLA and run the same command again: finished runs are skipped.
This set is separate from carla_full and never mixed into its train, val or test.

Splits (one town in one split only, so extra_val and extra_test have other physical signs than
extra_train):
- extra_train: Town06, Town04, Town02, Town13
- extra_val:   Town07, Town05, Town03, Town12
- extra_test:  Town11 (and Town01 with --with-town01). Never used for choosing anything.
Town15 (carla_full test) is not used. Town12 and Town13: their speed limit plates do not match the
type id (US mph plates), so they get no class: in_gtsrb = 0 and the printed number in boxes.csv.

Every run: five weathers, --balance, --label-untyped, --all-types (crops also for 40 and 90),
--boxes-csv, --min-width 8 (boxes under 12 px marked too_small) and --far (starts 50 to 75 m before a
sign, for far signs). Dusk: headlights. Night: headlights, high beams, exposure +4 (as carla_full).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from carla_sim.collect import DEFAULT_OUT

WEATHERS = ["clear", "cloudy", "rain", "dusk", "night"]
WEATHER_OPTIONS = {"dusk": ["--headlights"], "night": ["--headlights", "--high-beams", "--exposure", "4"]}
ALWAYS = ["--balance", "--label-untyped", "--all-types", "--boxes-csv", "--min-width", "8", "--far"]
MPH_TOWNS = {"Town12", "Town13"}

# split: (towns, frames per run, first seed)
FULL = {
    "extra_train": (["Town06", "Town04", "Town02", "Town13"], 60, 5000),
    "extra_val": (["Town07", "Town05", "Town03", "Town12"], 30, 6000),
    "extra_test": (["Town11"], 40, 7000),
}
TOWN01 = {"extra_test": (["Town01"], 40, 7100)}
# pilot: (split, town, weather, frames, seed); own seeds, own folder, extra_train towns only
PILOT = [("extra_train", "Town06", "clear", 40, 4000), ("extra_train", "Town06", "night", 40, 4001),
         ("extra_train", "Town02", "rain", 40, 4002), ("extra_train", "Town02", "dusk", 40, 4003),
         ("extra_train", "Town13", "cloudy", 40, 4004)]

EXTRA_README = """# CARLA supplementary set (M3-11)

Collected with `carla_sim/collect_extra.py` in CARLA 0.9.16 with the additional maps. Unzip it into `data/`,
so that this file is `data/carla_extra/README.md`. It is separate from `carla_full` and never mixed into its
train, val or test.

Same format as carla_full (`images/<split>`, `labels/<split>`, `frames.csv`, `crops_index.csv`,
`crops_extra.csv`, `data_carla.yaml`), with the splits extra_train, extra_val and extra_test, plus:

| Path | Content |
|---|---|
| `boxes.csv` | One row per labeled box: `image,split,weather,map,type_id,class_id,in_gtsrb,shape,printed_number,distance_m,distance_bin,box_x,box_y,box_w,box_h,too_small,visible_fraction,crop_path` |
| `crops/not_in_gtsrb/*.png` | Crops of typed signs without a GTSRB class (speed limits 40 and 90, and the Town12/13 mph plates); listed in `boxes.csv` only |

Splits: extra_train = Town06, Town04, Town02, Town13; extra_val = Town07, Town05, Town03, Town12;
extra_test = Town11 (and Town01 if collected). Each town is in one split only, so the physical signs differ.

Good to know:

- Labels go down to 8 px wide; `too_small = 1` marks boxes narrower than 12 px (the detector can ignore them).
- `in_gtsrb = 0`: speed limits 40 and 90, plates without a CARLA type, and every speed limit of Town12 and
  Town13. Those two towns use US mph plates whose type id does not match the plate (`speed_limit.30` shows
  20, `.50` shows 30, `.90` shows 55, `.120` shows 75): `printed_number` has the number on the plate.
- `crops_index.csv` lists GTSRB crops only, as in carla_full.
- Speed limit 50 is missing: the only real 50 signs are in Town15 (carla_full test), which is not used.
- Train only on extra_train. extra_test is for the final check of M1-08 and M2-07.
"""


def plan(out: Path, pilot: bool, with_town01: bool) -> list[dict]:
    runs = []
    if pilot:
        rows = PILOT
    else:
        rows = []
        splits = {**FULL}
        if with_town01:
            towns, frames, seed = FULL["extra_test"]
            splits["extra_test"] = (towns + TOWN01["extra_test"][0], frames, seed)
        for split, (towns, frames, first_seed) in splits.items():
            for t, town in enumerate(towns):
                for w, weather in enumerate(WEATHERS):
                    rows.append((split, town, weather, frames, first_seed + 10 * t + w))
    for split, town, weather, frames, seed in rows:
        args = ["--map", town, "--frames", str(frames), "--weather", weather, "--seed", str(seed), "--split", split,
                "--out", str(out), "--timeout", "900", *ALWAYS, *WEATHER_OPTIONS.get(weather, []),
                *(["--mph-plates"] if town in MPH_TOWNS else [])]
        runs.append({"split": split, "map": town, "weather": weather, "seed": seed, "frames": frames, "args": args})
    return runs


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pilot", action="store_true", help="only the pilot (about 200 frames)")
    ap.add_argument("--with-town01", action="store_true", help="also Town01 as a second extra_test town")
    ap.add_argument("--out", type=Path, default=None,
                    help="output folder (default: data/carla_extra, or data/carla_extra_pilot with --pilot)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan, collect nothing")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    out = args.out or DEFAULT_OUT.parent / ("carla_extra_pilot" if args.pilot else "carla_extra")
    runs = plan(out, args.pilot, args.with_town01)
    print(f"{len(runs)} runs, {sum(r['frames'] for r in runs)} frames, output {out}")
    for split in dict.fromkeys(r["split"] for r in runs):
        part = [r for r in runs if r["split"] == split]
        print(f"  {split:11} {len(part):3d} runs {sum(r['frames'] for r in part):5d} frames   towns: "
              f"{', '.join(dict.fromkeys(r['map'] for r in part))}")
    if args.dry_run:
        for r in runs:
            print("python -m carla_sim.collect " + " ".join(r["args"]))
        return
    for number, run in enumerate(runs, start=1):
        print(f"\n===== run {number}/{len(runs)}: {run['split']} {run['map']} {run['weather']} seed {run['seed']}",
              flush=True)
        if subprocess.run([sys.executable, "-m", "carla_sim.collect", *run["args"]]).returncode != 0:
            sys.exit(f"\nRun {number} stopped. Restart CARLA and run the same command again: "
                     "finished runs are skipped.")
    (out / "README.md").write_text(EXTRA_README, encoding="utf-8", newline="\n")
    print("\n===== all runs done, checking the set", flush=True)
    sys.exit(subprocess.run([sys.executable, "-m", "carla_sim.check_dataset", "--data", str(out)]).returncode)


if __name__ == "__main__":
    main()
