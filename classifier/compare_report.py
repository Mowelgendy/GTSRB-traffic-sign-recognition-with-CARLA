"""Compare finished training runs: one table (CSV) and one figure (M1-05).

Each run is read from classifier/runs/<name>/metrics.json or, if that folder is
gone, from report/results/m1_<name>.json. New metrics are copied to
report/results/m1_<name>.json (existing files are left alone).

Example:
  python -m classifier.compare_report --out optimizers --title "Optimizers" \
      --runs v2_aug50 opt_adam opt_rmsprop opt_sgd
writes report/results/m1_compare_optimizers.csv and
       report/figures/m1_compare_optimizers.png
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


def load(name, runs_dir, results_dir):
    for path in (runs_dir / name / "metrics.json", results_dir / f"m1_{name}.json"):
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8")), path
    raise SystemExit(f"run '{name}' not found in {runs_dir} or {results_dir}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True, help="run names, in the order to show")
    p.add_argument("--out", required=True, help="short name for the output files")
    p.add_argument("--title", default="Comparison")
    p.add_argument("--runs-dir", type=Path, default=ROOT / "classifier" / "runs")
    p.add_argument("--results-dir", type=Path, default=ROOT / "report" / "results")
    p.add_argument("--figures-dir", type=Path, default=ROOT / "report" / "figures")
    args = p.parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    rows, hist = [], {}
    for name in args.runs:
        res, path = load(name, args.runs_dir, args.results_dir)
        target = args.results_dir / f"m1_{name}.json"
        if path != target and not target.exists():
            shutil.copy(path, target)
        cfg = res["config"]
        best = next(h for h in res["history"] if h["epoch"] == res["best_epoch"])
        sec = sum(h["seconds"] for h in res["history"]) / len(res["history"])
        model = cfg["model"] + ("" if cfg["model"] == "smallcnn" else
                                (" (scratch)" if cfg.get("no_pretrained") else " (ImageNet)"))
        rows.append(dict(run=name, model=model, optimizer=cfg["optimizer"], lr=cfg["lr"],
                         batch=cfg["batch_size"], aug=cfg["aug_strength"], params=res["parameters"],
                         best_val_acc=round(100 * res["best_val_acc"], 2), best_epoch=res["best_epoch"],
                         epochs_run=res["epochs_run"], train_acc=round(100 * best["train_acc"], 2),
                         sec_per_epoch=round(sec, 1)))
        hist[name] = res["history"]

    csv_path = args.results_dir / f"m1_compare_{args.out}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{'run':<16}{'model':<18}{'opt':<8}{'lr':<8}{'params':>10}{'val%':>7}{'ep':>4}{'s/ep':>7}")
    for r in rows:
        print(f"{r['run']:<16}{r['model']:<18}{r['optimizer']:<8}{r['lr']:<8}{r['params']:>10}"
              f"{r['best_val_acc']:>7}{r['best_epoch']:>4}{r['sec_per_epoch']:>7}")

    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4))
    names = [r["run"] for r in rows]
    vals = [r["best_val_acc"] for r in rows]
    bars = a.bar(names, vals)
    a.bar_label(bars, fmt="%.2f", fontsize=8)
    a.set_ylim(max(0, min(vals) - 1.5), min(100, max(vals) + 0.6))
    a.set_ylabel("best validation accuracy (%)"); a.set_title(args.title)
    a.tick_params(axis="x", labelrotation=30, labelsize=8); a.grid(axis="y", alpha=0.3)
    for name in names:
        b.plot([h["epoch"] for h in hist[name]], [100 * h["val_acc"] for h in hist[name]], label=name)
    b.set_xlabel("epoch"); b.set_ylabel("validation accuracy (%)"); b.set_title("Validation curves")
    b.set_ylim(90, 100); b.legend(fontsize=8); b.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.figures_dir / f"m1_compare_{args.out}.png", dpi=150)
    print("saved", csv_path.name, "and the figure")


if __name__ == "__main__":
    main()
