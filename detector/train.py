"""Train a small YOLO detector on GTSDB, one class `sign` (issue M2-02).

Run from the repository root, after `python -m detector.prepare_gtsdb`:

    python -m detector.train                                  # full run: 960 px, 50 epochs
    python -m detector.train --epochs 1 --imgsz 320 --fraction 0.1 --name smoke   # 1-minute test
    python -m detector.train --eval-only                      # evaluate detector/weights/best.pt
    python -m detector.train --help

Writes:
    detector/runs/<name>/                 ultralytics run folder (git-ignored)
    detector/weights/best.pt              best weights (git-ignored, goes on the shared Drive)
    report/results/detector.csv           precision, recall, mAP50, mAP50-95 on the val split
    report/figures/m2_train_curves.png    loss and metric curves of the run

Assumptions (also in detector/README.md):
1. "Validation set" = the val split from prepare_gtsdb.py (the official GTSDB test images).
   ultralytics picks the best epoch on it, so these numbers are slightly optimistic; the
   report should say so. There is no separate GTSDB test split in the plan.
2. precision and recall are ultralytics' values at the confidence that maximizes F1;
   mAP50 is mAP at IoU 0.5, mAP50-95 the COCO-style average over IoU 0.5..0.95.
3. Default model yolo11n.pt (the newest nano model); yolov8n.pt works the same way.
   The pretrained COCO weights are downloaded by ultralytics on first use.
4. Default batch: 16 on a GPU, 8 on a CPU (960 px images need a lot of memory).
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np

SEED = 42
WEIGHTS_DIR = Path("detector/weights")
RUNS_DIR = Path("detector/runs")
RESULTS_CSV = Path("report/results/detector.csv")
CURVES_FIG = Path("report/figures/m2_train_curves.png")
CSV_COLUMNS = ["experiment", "train_set", "test_set", "metric", "value", "notes"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def pick_device(requested: str | None) -> str:
    """'0' (first GPU) if CUDA is available, else 'cpu', unless the user asked for one."""
    if requested:
        return requested
    import torch
    return "0" if torch.cuda.is_available() else "cpu"


def device_name(device: str) -> str:
    import torch
    if device != "cpu" and torch.cuda.is_available():
        return torch.cuda.get_device_name(int(device.split(",")[0]))
    import platform
    return f"CPU ({platform.processor() or platform.machine()})"


def append_results(rows: list[list], csv_path: Path = RESULTS_CSV) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not csv_path.exists() or csv_path.stat().st_size == 0
    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(CSV_COLUMNS)
        writer.writerows(rows)


def evaluate(weights: Path, args, device: str, experiment: str, extra_notes: str) -> dict:
    """Validate `weights` on the val split and append the four metrics to detector.csv."""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    m = model.val(
        data=str(args.data), imgsz=args.imgsz, batch=args.batch, device=device,
        split="val", seed=args.seed, plots=True, verbose=False,
        project=str(RUNS_DIR.resolve()), name=f"{experiment}_val", exist_ok=True,
    )
    metrics = {
        "precision": float(m.box.mp),
        "recall": float(m.box.mr),
        "mAP50": float(m.box.map50),
        "mAP50-95": float(m.box.map),
    }
    notes = f"weights={weights.as_posix()}; imgsz={args.imgsz}; device={device_name(device)}"
    if extra_notes:
        notes = f"{extra_notes}; {notes}"
    rows = [[experiment, "gtsdb_train", "gtsdb_val", k, round(v, 4), notes]
            for k, v in metrics.items()]
    append_results(rows)

    print(f"\nValidation on GTSDB val ({experiment}):")
    for k, v in metrics.items():
        print(f"  {k:<10} {v:.4f}")
    print(f"Appended to {RESULTS_CSV}")
    return metrics


def plot_curves(results_csv: Path, out_png: Path, title: str = "") -> None:
    """Loss and metric curves per epoch from ultralytics' results.csv.

    Drawn here because ultralytics 8.4 saves its own plots as SVG only.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(results_csv, newline="") as f:
        rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]
    col = lambda name: [float(r[name]) for r in rows]
    epoch = col("epoch")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for name, label in (("box_loss", "box"), ("cls_loss", "cls"), ("dfl_loss", "dfl")):
        axes[0].plot(epoch, col(f"train/{name}"), label=f"train {label}")
        axes[1].plot(epoch, col(f"val/{name}"), label=f"val {label}")
    axes[0].set_title("training loss")
    axes[1].set_title("validation loss")
    # epoch 1 cls loss is huge before the new head settles; keep the scale readable
    for ax in axes[:2]:
        ys = [y for line in ax.get_lines() for y in line.get_ydata()[1:]]
        if ys:
            ax.set_ylim(0, max(ys) * 1.1)
    for name, label in (("precision(B)", "precision"), ("recall(B)", "recall"),
                        ("mAP50(B)", "mAP50"), ("mAP50-95(B)", "mAP50-95")):
        axes[2].plot(epoch, col(f"metrics/{name}"), label=label)
    axes[2].set_ylim(0, 1)
    axes[2].set_title("validation metrics")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


def train(args, device: str) -> tuple[Path, str]:
    from ultralytics import YOLO

    model = YOLO(args.model)
    start = time.time()
    model.train(
        data=str(args.data), imgsz=args.imgsz, epochs=args.epochs, batch=args.batch,
        device=device, seed=args.seed, deterministic=True, patience=args.patience,
        workers=args.workers, fraction=args.fraction, cache=args.cache,
        project=str(RUNS_DIR.resolve()), name=args.name, exist_ok=True,
        plots=True, verbose=True,
    )
    minutes = (time.time() - start) / 60

    save_dir = Path(model.trainer.save_dir)
    best = Path(model.trainer.best)
    if not best.exists():
        best = save_dir / "weights" / "last.pt"
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, WEIGHTS_DIR / "best.pt")
    print(f"\nTraining took {minutes:.1f} min. Best weights: {best} -> {WEIGHTS_DIR / 'best.pt'}")

    results_csv = save_dir / "results.csv"
    if results_csv.exists():
        plot_curves(results_csv, CURVES_FIG, title=f"{args.name} on GTSDB")
        print(f"Training curves: {CURVES_FIG}")

    notes = (f"model={args.model}; epochs={args.epochs}; batch={args.batch}; "
             f"fraction={args.fraction}; train_time_min={minutes:.1f}")
    return WEIGHTS_DIR / "best.pt", notes


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Train a small YOLO sign detector on GTSDB (one class 'sign'). "
                    "Run from the repo root after python -m detector.prepare_gtsdb.")
    parser.add_argument("--data", type=Path, default=Path("detector/data_gtsdb.yaml"),
                        help="dataset yaml (default: detector/data_gtsdb.yaml)")
    parser.add_argument("--model", default="yolo11n.pt",
                        help="starting weights, e.g. yolo11n.pt or yolov8n.pt (default: yolo11n.pt)")
    parser.add_argument("--imgsz", type=int, default=960,
                        help="training image size; signs are small, keep >= 960 if memory allows")
    parser.add_argument("--epochs", type=int, default=50, help="number of epochs (default: 50)")
    parser.add_argument("--batch", type=int, default=None,
                        help="batch size (default: 16 on a GPU, 8 on a CPU)")
    parser.add_argument("--seed", type=int, default=SEED, help="random seed (default: 42)")
    parser.add_argument("--device", default=None,
                        help="'0' for the first GPU, 'cpu' for the CPU (default: GPU if available)")
    parser.add_argument("--patience", type=int, default=15,
                        help="stop after this many epochs without improvement (default: 15)")
    parser.add_argument("--workers", type=int, default=4, help="data loader workers (default: 4)")
    parser.add_argument("--fraction", type=float, default=1.0,
                        help="fraction of the training images to use; 0.1 for a quick test")
    parser.add_argument("--cache", action="store_true",
                        help="cache images in RAM (faster, needs about 1 GB extra at 960 px)")
    parser.add_argument("--name", default=None,
                        help="run name (default: yolo11n_960 style, from model and imgsz)")
    parser.add_argument("--eval-only", action="store_true",
                        help="skip training, evaluate --weights on the val split and write the CSV")
    parser.add_argument("--plot-only", type=Path, default=None, metavar="RESULTS_CSV",
                        help="only redraw report/figures/m2_train_curves.png from a run's results.csv")
    parser.add_argument("--weights", type=Path, default=WEIGHTS_DIR / "best.pt",
                        help="weights for --eval-only (default: detector/weights/best.pt)")
    args = parser.parse_args(argv)

    if args.plot_only:
        plot_curves(args.plot_only, CURVES_FIG, title=f"{args.plot_only.parent.name} on GTSDB")
        print(f"Training curves: {CURVES_FIG}")
        return
    if not args.data.exists():
        raise SystemExit(f"{args.data} not found. Run python -m detector.prepare_gtsdb first.")
    os.environ.setdefault("PYTHONHASHSEED", str(args.seed))
    set_seed(args.seed)

    device = pick_device(args.device)
    if args.batch is None:
        args.batch = 8 if device == "cpu" else 16
    if args.name is None:
        args.name = f"{Path(args.model).stem}_{args.imgsz}"
    print(f"Device: {device_name(device)} | batch {args.batch} | imgsz {args.imgsz} | run {args.name}")

    if args.eval_only:
        if not args.weights.exists():
            raise SystemExit(f"{args.weights} not found. Train first, or download best.pt from the "
                             "shared Drive (folder Detector/) into detector/weights/.")
        evaluate(args.weights, args, device, experiment=f"gtsdb_{args.name}", extra_notes="eval-only")
        return

    best, notes = train(args, device)
    evaluate(best, args, device, experiment=f"gtsdb_{args.name}", extra_notes=notes)
    print("\nNext: upload detector/weights/best.pt to the shared Drive folder Detector/ "
          "and put the link in detector/README.md.")


if __name__ == "__main__":
    main()
