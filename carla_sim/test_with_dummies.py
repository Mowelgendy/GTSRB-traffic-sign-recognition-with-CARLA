"""Prove that the experiment harness runs end to end with the dummy functions (issue M3-07).

No CARLA server, no PyTorch and no weights needed. Run from the repository root:

    python -m carla_sim.test_with_dummies
    python -m carla_sim.test_with_dummies --frames 40

Runs experiments.py (sweep, then test) with common/dummies.py on the first frames of val and test
of data/carla_full. Everything is written to a temporary folder: the real results, the test-run
log and the cache are not touched. Then it checks the outputs:
- every output file exists and has rows,
- per row: missed + rejected + wrong class + correct = signs, found = signs - missed,
  every rate is between 0 and 1,
- the weather rows add up to the "all" row,
- a second test run is refused, and --force lets it run.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

from carla_sim import experiments
from carla_sim.collect import read_csv


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=experiments.DEFAULT_OUT.parent / "carla_full",
                    help="dataset folder (default: data/carla_full)")
    ap.add_argument("--frames", type=int, default=30, help="frames per split (default: 30)")
    return ap.parse_args()


def check(condition: bool, message: str, problems: list[str]) -> None:
    if not condition:
        problems.append(message)


def main() -> None:
    args = parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="m3_dummies_"))
    problems: list[str] = []
    try:
        base = ["--data", str(args.data), "--results", str(tmp / "results"), "--figures", str(tmp / "figures"),
                "--dummy", "--limit", str(args.frames)]
        experiments.main(["sweep", *base])
        experiments.main(["test", *base])
        for name in ("sim_to_real.csv", "sim_to_real_sweep_val.csv", "sim_to_real_choice.csv",
                     "sim_to_real_test_runs.csv", "m3_failures_before.csv"):
            check(bool(read_csv(tmp / "results" / name)), f"{name} is missing or empty", problems)
        rows = read_csv(tmp / "results" / "sim_to_real.csv")
        check({(r["models"], r["split"]) for r in rows} ==
              {(m, s) for m in experiments.MODELS for s in ("val", "test")}, "not every model and split", problems)
        for r in rows:
            if r["group"] == experiments.NOT_IN_GTSRB:
                continue
            n = int(r["signs"])
            parts = sum(int(r[k]) for k in ("missed_by_detector", "rejected_by_classifier", "wrong_class",
                                            "correct"))
            check(parts == n, f"{r['models']} {r['split']} {r['group']}: parts {parts} != signs {n}", problems)
            check(int(r["found"]) == n - int(r["missed_by_detector"]), f"{r['group']}: found is wrong", problems)
            for k in ("detector_recall", "classifier_accuracy_on_found", "end_to_end_rate"):
                check(r[k] == "" or 0 <= float(r[k]) <= 1, f"{r['group']}: {k} = {r[k]}", problems)
        for model in experiments.MODELS:
            for split in ("val", "test"):
                part = [r for r in rows if r["models"] == model and r["split"] == split]
                total = next(r for r in part if r["group_type"] == "all")
                weather = [r for r in part if r["group_type"] == "weather"]
                for key in ("signs", "correct", "frames", "false_alarms_background"):
                    check(sum(int(r[key]) for r in weather) == int(total[key]),
                          f"{model} {split}: weather rows do not add up for {key}", problems)
        try:
            experiments.main(["test", *base])
            problems.append("a second test run was not refused")
        except SystemExit as stop:
            check("already run" in str(stop), f"unexpected stop: {stop}", problems)
        experiments.main(["test", *base, "--force"])
        check(len(read_csv(tmp / "results" / "sim_to_real_test_runs.csv")) == 2 * len(experiments.MODELS),
              "the forced run is not in the log", problems)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if problems:
        print("\n".join(f"PROBLEM: {p}" for p in problems))
        sys.exit(f"TEST FAILED: {len(problems)} problem(s).")
    print("\nTEST PASSED: the harness runs end to end with the dummy functions and its numbers add up.")


if __name__ == "__main__":
    main()
