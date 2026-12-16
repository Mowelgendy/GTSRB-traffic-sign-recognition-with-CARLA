"""Build the augmentation ablation table and figure (M1-04).

Reads one metrics.json per run, from classifier/runs/<name>/ or, if the run
folder is gone, from report/results/m1_<name>.json. Writes:
  report/results/m1_aug_ablation.csv
  report/figures/m1_aug_ablation.png
It also copies each run's metrics to report/results/m1_<name>.json.

Run:  python -m classifier.ablation_report
"""
import argparse
import csv
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
# augmentation strength -> run name used with train.py --name
RUNS = {0.0: "v2_noaug", 0.25: "v2_aug25", 0.5: "v2_aug50", 1.0: "v2_aug100", 1.5: "v2_aug150"}


def load(name: str, runs_dir: Path, results_dir: Path):
    for path in (runs_dir / name / "metrics.json", results_dir / f"m1_{name}.json"):
        if path.exists():
            return json.loads(path.read_text()), path
    return None, None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-dir", type=Path, default=ROOT / "classifier" / "runs")
    p.add_argument("--results-dir", type=Path, default=ROOT / "report" / "results")
    p.add_argument("--figures-dir", type=Path, default=ROOT / "report" / "figures")
    args = p.parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    rows, data = [], {}
    for strength, name in RUNS.items():
        res, path = load(name, args.runs_dir, args.results_dir)
        if res is None:
            print(f"missing run {name} (strength {strength}), skipped")
            continue
        target = args.results_dir / f"m1_{name}.json"
        if path != target:
            shutil.copy(path, target)
        best = next(h for h in res["history"] if h["epoch"] == res["best_epoch"])
        rows.append(dict(strength=strength, run=name, best_val_acc=round(100 * res["best_val_acc"], 2),
                         best_epoch=res["best_epoch"], epochs_run=res["epochs_run"],
                         train_acc=round(100 * best["train_acc"], 2),
                         gap=round(100 * (best["train_acc"] - res["best_val_acc"]), 2),
                         minutes=round(res["train_seconds"] / 60, 1)))
        data[strength] = res
    if not rows:
        raise SystemExit("no runs found")

    with open(args.results_dir / "m1_aug_ablation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{'strength':>8} {'val%':>7} {'epoch':>5} {'train%':>7} {'gap':>6}")
    for r in rows:
        print(f"{r['strength']:>8} {r['best_val_acc']:>7} {r['best_epoch']:>5} {r['train_acc']:>7} {r['gap']:>6}")

    best_s = max(rows, key=lambda r: r["best_val_acc"])["strength"]
    worst_s = min(rows, key=lambda r: r["best_val_acc"])["strength"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    a.plot([r["strength"] for r in rows], [r["best_val_acc"] for r in rows], "o-", label="validation")
    a.plot([r["strength"] for r in rows], [r["train_acc"] for r in rows], "s--", label="train (same epoch)")
    a.set_xlabel("augmentation strength"); a.set_ylabel("accuracy (%)")
    a.set_title("Accuracy against augmentation strength"); a.legend(); a.grid(alpha=0.3)
    for s, style in ((best_s, "-"), (worst_s, "--")):
        hist = data[s]["history"]
        b.plot([h["epoch"] for h in hist], [100 * h["val_acc"] for h in hist], style,
               label=f"val, strength {s}" + (" (best)" if s == best_s else " (worst)"))
        b.plot([h["epoch"] for h in hist], [100 * h["train_acc"] for h in hist], style, alpha=0.5,
               label=f"train, strength {s}")
    b.set_xlabel("epoch"); b.set_ylabel("accuracy (%)"); b.set_title("Best and worst run")
    b.legend(fontsize=8); b.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.figures_dir / "m1_aug_ablation.png", dpi=150)
    print("saved table and figure")


if __name__ == "__main__":
    main()
