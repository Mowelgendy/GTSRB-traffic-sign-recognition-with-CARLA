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

    print("\n===== all runs done, checking the dataset", flush=True)
    check = subprocess.run([sys.executable, "-m", "carla_sim.check_dataset", "--data", str(args.out)])
    sys.exit(check.returncode)


if __name__ == "__main__":
    main()
