"""Detector experiments: image size, model size, augmentation (issue M2-04).

Run from the repository root, after `python -m detector.prepare_gtsdb`, on a GPU:

    python -m detector.experiments                       # all 6 runs, about 1.5 to 2 h on a T4
    python -m detector.experiments --smoke               # 1 epoch, 10% of the data: checks the flow
    python -m detector.experiments --report-only         # only redraw the figure from the CSV
    python -m detector.experiments --help

Runs (same seed 42, same 50 epochs, same split, COCO-pretrained starting weights):
    n640, n960, n1280        YOLO11n at three image sizes (n960 is the baseline)
    s<best>                  YOLO11s at the best of those sizes
    n<best>_nomosaic         YOLO11n, mosaic augmentation switched off
    n<best>_strongaug        YOLO11n, stronger scale (0.9) and HSV (h 0.03, s 0.9, v 0.6)
"best" = highest recall among the three sizes, ties broken by mAP50-95: recall matters
most, because the classifier can reject a false box but a missed sign is lost.

Writes:
    <runs-dir>/<run>/                     ultralytics run folders (best.pt inside)
    report/results/detector_experiments.csv   one row per run (wide table)
    report/figures/m2_detector_experiments.png

The script is resumable: runs already in the CSV are skipped, so after a disconnect
just start it again with the same --runs-dir and --csv.

Assumptions (also in detector/README.md):
1. Metrics are on the GTSDB val split, which ultralytics also uses to pick the best epoch,
   so they are slightly optimistic. There is no separate GTSDB test split.
2. precision/recall: ultralytics' values at the confidence with the best F1.
3. ms per image on CPU: median of 30 single-image predictions on the first 30 val images
   (after 3 warm-up images), batch 1, at the run's image size, including pre- and
   post-processing. Measured on whatever CPU runs the script; the machine is in `notes`.
4. Baseline augmentation = ultralytics defaults (mosaic 1.0, scale 0.5, hsv 0.015/0.7/0.4,
   fliplr 0.5). Horizontal flip stays on for the detector: it only answers "sign or not",
   and a mirrored sign is still a sign. The classifier never sees flipped images.
5. Batch 16; 8 for YOLO11s at 1280 to fit in T4 memory.
"""
from __future__ import annotations

import argparse
import csv
import os
import platform
import random
import statistics
import time
from pathlib import Path

import numpy as np

SEED = 42
CSV_PATH = Path("report/results/detector_experiments.csv")
FIG_PATH = Path("report/figures/m2_detector_experiments.png")
COLUMNS = ["experiment", "setting", "model", "imgsz", "augmentation", "epochs",
           "train_set", "test_set", "precision", "recall", "mAP50", "mAP50-95",
           "train_minutes", "cpu_ms_per_image", "gpu", "notes"]
OPTIMISTIC = "val split also picks the best epoch, so numbers are slightly optimistic"
STRONG_AUG = {"scale": 0.9, "hsv_h": 0.03, "hsv_s": 0.9, "hsv_v": 0.6}
NO_MOSAIC = {"mosaic": 0.0, "close_mosaic": 0}


# ---------------------------------------------------------------- csv helpers

def read_rows(csv_path: Path) -> list[dict]:
    if not csv_path.exists():
        return []
    with open(csv_path, newline="") as f:
        return list(csv.DictReader(f))


def append_row(csv_path: Path, row: dict) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new = not csv_path.exists() or csv_path.stat().st_size == 0
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in COLUMNS})


# ---------------------------------------------------------------- one run

def cpu_ms_per_image(weights: Path, imgsz: int, val_dir: Path, n: int = 30) -> float:
    import cv2
    from ultralytics import YOLO

    paths = sorted(p for p in val_dir.iterdir() if p.suffix.lower() in {".jpg", ".png"})[:n + 3]
    images = [cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR) for p in paths]
    model = YOLO(str(weights))
    times = []
    for i, img in enumerate(images):
        t0 = time.perf_counter()
        model.predict(img, imgsz=imgsz, device="cpu", verbose=False)
        if i >= 3:  # first 3 are warm-up
            times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times)


def run_one(name: str, model: str, imgsz: int, aug_name: str, aug: dict, args) -> dict:
    import torch
    from ultralytics import YOLO

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = 0 if torch.cuda.is_available() else "cpu"
    batch = 8 if (model.startswith("yolo11s") and imgsz >= 1280) else args.batch
    print(f"\n=== {name}: {model} imgsz={imgsz} aug={aug_name} batch={batch} ===", flush=True)

    yolo = YOLO(model)
    t0 = time.time()
    yolo.train(data=str(args.data), imgsz=imgsz, epochs=args.epochs, batch=batch,
               device=device, seed=args.seed, deterministic=True, patience=args.epochs,
               fraction=args.fraction, workers=args.workers, cache=False,
               project=str(Path(args.runs_dir).resolve()), name=name, exist_ok=True,
               plots=False, verbose=False, **aug)
    minutes = (time.time() - t0) / 60
    best = Path(yolo.trainer.best)
    if not best.exists():
        best = Path(yolo.trainer.save_dir) / "weights" / "last.pt"

    m = YOLO(str(best)).val(data=str(args.data), imgsz=imgsz, batch=batch, device=device,
                            split="val", plots=False, verbose=False,
                            project=str(Path(args.runs_dir).resolve()), name=f"{name}_val",
                            exist_ok=True)
    val_dir = Path(os.environ.get("DATA_ROOT", "./data")) / "gtsdb_yolo" / "images" / "val"
    ms = cpu_ms_per_image(best, imgsz, val_dir)
    cpu = platform.processor() or platform.machine()
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    row = {
        "experiment": f"m2-04_{name}", "setting": name, "model": Path(model).stem,
        "imgsz": imgsz, "augmentation": aug_name, "epochs": args.epochs,
        "train_set": "gtsdb_train" if args.fraction == 1 else f"gtsdb_train x{args.fraction}",
        "test_set": "gtsdb_val",
        "precision": round(float(m.box.mp), 4), "recall": round(float(m.box.mr), 4),
        "mAP50": round(float(m.box.map50), 4), "mAP50-95": round(float(m.box.map), 4),
        "train_minutes": round(minutes, 1), "cpu_ms_per_image": round(ms, 1), "gpu": gpu,
        "notes": f"{OPTIMISTIC}; seed {args.seed}; batch {batch}; CPU timing on {cpu} "
                 f"({os.cpu_count()} threads); weights {best.as_posix()}",
    }
    append_row(args.csv, row)
    print(f"{name}: P={row['precision']} R={row['recall']} mAP50={row['mAP50']} "
          f"mAP50-95={row['mAP50-95']} train={row['train_minutes']} min "
          f"cpu={row['cpu_ms_per_image']} ms/img", flush=True)
    return row


def best_size(rows: list[dict], sizes: list[int]) -> int:
    size_rows = [r for r in rows if r["setting"] in {f"n{s}" for s in sizes}]
    top = max(size_rows, key=lambda r: (float(r["recall"]), float(r["mAP50-95"])))
    return int(top["imgsz"])


# ---------------------------------------------------------------- figure

def draw_figure(csv_path: Path, fig_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = read_rows(csv_path)
    if not rows:
        print(f"No rows in {csv_path}; nothing to draw.")
        return
    names = [r["setting"] for r in rows]
    metrics = ["precision", "recall", "mAP50", "mAP50-95"]
    colors = ["#4C78A8", "#E45756", "#54A24B", "#B279A2"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 4.8),
                                   gridspec_kw={"width_ratios": [1.6, 1]})
    x = np.arange(len(rows))
    width = 0.2
    for i, (met, col) in enumerate(zip(metrics, colors)):
        vals = [float(r[met]) for r in rows]
        bars = ax1.bar(x + (i - 1.5) * width, vals, width, label=met, color=col)
        if met == "recall":
            for b, v in zip(bars, vals):
                ax1.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.3f}",
                         ha="center", va="bottom", fontsize=7, rotation=90)
    lo = min(float(r[m]) for r in rows for m in metrics)
    ax1.set_ylim(max(0.0, lo - 0.08), 1.0)
    ax1.set_xticks(x, names, rotation=20, ha="right")
    ax1.set_title("GTSDB val (slightly optimistic: also used to pick the best epoch)", fontsize=10)
    ax1.legend(ncol=4, fontsize=8, loc="lower right")
    ax1.grid(axis="y", alpha=0.3)

    for r, col in zip(rows, plt.cm.tab10.colors):
        ax2.scatter(float(r["cpu_ms_per_image"]), float(r["recall"]), s=60, color=col)
        ax2.annotate(r["setting"], (float(r["cpu_ms_per_image"]), float(r["recall"])),
                     textcoords="offset points", xytext=(5, 4), fontsize=8)
    ax2.set_xlabel("CPU ms per image (batch 1)")
    ax2.set_ylabel("recall")
    ax2.set_title("recall against CPU speed", fontsize=10)
    ax2.grid(alpha=0.3)
    fig.suptitle("Detector experiments (M2-04): image size, model size, augmentation")
    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=110)
    plt.close(fig)
    print(f"Figure: {fig_path}")


def print_table(csv_path: Path) -> None:
    rows = read_rows(csv_path)
    print(f"\n{'setting':<22}{'P':>7}{'R':>7}{'mAP50':>8}{'mAP50-95':>10}{'train min':>11}{'CPU ms':>9}")
    for r in rows:
        print(f"{r['setting']:<22}{float(r['precision']):>7.3f}{float(r['recall']):>7.3f}"
              f"{float(r['mAP50']):>8.3f}{float(r['mAP50-95']):>10.3f}"
              f"{float(r['train_minutes']):>11.1f}{float(r['cpu_ms_per_image']):>9.1f}")


# ---------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Detector experiments on GTSDB: image size, model size, augmentation. "
                    "Run from the repo root on a GPU. Resumable.")
    parser.add_argument("--data", type=Path, default=Path("detector/data_gtsdb.yaml"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--sizes", type=int, nargs="+", default=[640, 960, 1280],
                        help="image sizes for YOLO11n (default: 640 960 1280)")
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--runs-dir", default="detector/runs/experiments",
                        help="where the run folders go (put it on Google Drive in Colab)")
    parser.add_argument("--csv", type=Path, default=CSV_PATH)
    parser.add_argument("--figure", type=Path, default=FIG_PATH)
    parser.add_argument("--smoke", action="store_true",
                        help="1 epoch, 10%% of the data, sizes 320 416, separate CSV: tests the flow")
    parser.add_argument("--report-only", action="store_true",
                        help="only print the table and redraw the figure from the CSV")
    args = parser.parse_args(argv)

    if args.smoke:
        args.epochs, args.fraction, args.sizes = 1, 0.1, [320, 416]
        args.csv = args.csv.with_name("detector_experiments_smoke.csv")
        args.figure = args.figure.with_name("m2_detector_experiments_smoke.png")
        args.runs_dir = str(Path(args.runs_dir) / "smoke")

    if args.report_only:
        print_table(args.csv)
        draw_figure(args.csv, args.figure)
        return
    if not args.data.exists():
        raise SystemExit(f"{args.data} not found. Run python -m detector.prepare_gtsdb first.")

    done = {r["setting"] for r in read_rows(args.csv)}
    for s in args.sizes:
        if f"n{s}" in done:
            print(f"skip n{s} (already in {args.csv})")
        else:
            run_one(f"n{s}", "yolo11n.pt", s, "baseline", {}, args)

    best = best_size(read_rows(args.csv), args.sizes)
    print(f"\nBest image size by recall: {best}")
    later = [
        (f"s{best}", "yolo11s.pt", best, "baseline", {}),
        (f"n{best}_nomosaic", "yolo11n.pt", best, "no mosaic", NO_MOSAIC),
        (f"n{best}_strongaug", "yolo11n.pt", best, "strong scale+HSV", STRONG_AUG),
    ]
    for name, model, imgsz, aug_name, aug in later:
        if name in {r["setting"] for r in read_rows(args.csv)}:
            print(f"skip {name} (already in {args.csv})")
        else:
            run_one(name, model, imgsz, aug_name, aug, args)

    print_table(args.csv)
    draw_figure(args.csv, args.figure)


if __name__ == "__main__":
    main()
