"""Detector round 1: fine-tune the detector on CARLA train frames (issue M2-07).

Run from the repository root, on a GPU (see detector/finetune_carla_colab.ipynb):

    python -m detector.finetune_carla --setting carla      # (a) CARLA train frames only
    python -m detector.finetune_carla --setting mixed      # (b) CARLA train + GTSDB train
    python -m detector.finetune_carla --setting carla --epochs 30 --lr0 0.001 --name r1_carla_e30
    python -m detector.finetune_carla --help

Each run starts from the final M2-04 detector (best_n1280.pt: YOLO11n, 1280 px, strong
augmentation) and keeps the same strong augmentation (scale 0.9, HSV 0.03 / 0.9 / 0.6).
It writes the run folder to --runs-dir and appends one row per run to
report/results/m2_carla_round1_runs.csv (resumable: a run already in the CSV is skipped).

Data rules (from the issue):
- Training uses data/carla_full/images/train ONLY (1,500 frames, towns 04 to 07), and for
  setting (b) also data/gtsdb_yolo/images/train.
- CARLA val (300 frames) is what ultralytics validates on during training, so it picks the
  best epoch, and it is used to choose between the runs. It is never trained on.
- CARLA test is not opened at all.
Assumptions:
- Fixed number of epochs (default 40), no early stopping, seed 42, batch 16, cache off
  (CARLA frames are 1280 x 720 PNGs; caching 1,500 of them in RAM does not fit a Colab
  runtime safely).
- optimizer=auto, as in M2-02 and M2-04, unless --lr0 is given (then AdamW with that lr0).
"""
from __future__ import annotations

import argparse
import csv
import os
import platform
import time
from pathlib import Path

SEED = 42
STRONG_AUG = {"scale": 0.9, "hsv_h": 0.03, "hsv_s": 0.9, "hsv_v": 0.6}
CSV_PATH = Path("report/results/m2_carla_round1_runs.csv")
COLUMNS = ["run", "setting", "train_set", "start_weights", "epochs", "lr0", "batch", "imgsz",
           "train_minutes", "carla_val_precision", "carla_val_recall", "carla_val_mAP50",
           "carla_val_mAP50-95", "gtsdb_val_precision", "gtsdb_val_recall", "gtsdb_val_mAP50",
           "gpu", "weights", "notes"]


def write_yaml(path: Path, train: list[Path], val: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Written by detector/finetune_carla.py. Absolute paths; one class.", "train:"]
    lines += [f"  - {p.resolve().as_posix()}" for p in train]
    lines += [f"val: {val.resolve().as_posix()}", "names:", "  0: sign", ""]
    path.write_text("\n".join(lines))
    return path


def default_start() -> Path:
    for p in (Path("detector/weights/best_n1280.pt"), Path("detector/weights/best.pt")):
        if p.exists():
            return p
    return Path("detector/weights/best_n1280.pt")


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main(argv: list[str] | None = None) -> None:
    data_root = Path(os.environ.get("DATA_ROOT", "./data"))
    p = argparse.ArgumentParser(description="Fine-tune the sign detector on CARLA train frames "
                                "(setting carla) or CARLA + GTSDB train (setting mixed). Run from the repo root.")
    p.add_argument("--setting", choices=["carla", "mixed"], required=True)
    p.add_argument("--start", type=Path, default=default_start(),
                   help="starting weights (default: detector/weights/best_n1280.pt, else best.pt)")
    p.add_argument("--carla", type=Path, default=data_root / "carla_full")
    p.add_argument("--gtsdb", type=Path, default=data_root / "gtsdb_yolo")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--lr0", type=float, default=None, help="if given: AdamW with this lr0 (default: optimizer auto)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--name", default=None, help="run name (default: r1_<setting>)")
    p.add_argument("--runs-dir", default="detector/runs/carla")
    p.add_argument("--csv", type=Path, default=CSV_PATH)
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args(argv)

    name = args.name or f"r1_{args.setting}"
    if any(r["run"] == name for r in read_rows(args.csv)):
        print(f"{name} is already in {args.csv}; skipping (use another --name for a new run).")
        return
    for f in (args.start, args.carla / "images" / "train", args.carla / "images" / "val"):
        if not f.exists():
            raise SystemExit(f"{f} not found (see detector/README.md, section Round 1: CARLA).")
    train = [args.carla / "images" / "train"]
    if args.setting == "mixed":
        if not (args.gtsdb / "images" / "train").exists():
            raise SystemExit(f"{args.gtsdb}/images/train not found. Run python -m detector.prepare_gtsdb.")
        train.append(args.gtsdb / "images" / "train")
    runs = Path(args.runs_dir).resolve()
    data_yaml = write_yaml(runs / f"{name}_data.yaml", train, args.carla / "images" / "val")
    gtsdb_yaml = write_yaml(runs / "gtsdb_val.yaml", [args.gtsdb / "images" / "train"],
                            args.gtsdb / "images" / "val")

    import torch
    from ultralytics import YOLO

    device = 0 if torch.cuda.is_available() else "cpu"
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else f"CPU ({platform.processor()})"
    opt = {"optimizer": "AdamW", "lr0": args.lr0} if args.lr0 else {}
    print(f"=== {name}: setting {args.setting}, start {args.start}, {args.epochs} epochs, "
          f"imgsz {args.imgsz}, batch {args.batch}, {gpu} ===", flush=True)
    model = YOLO(str(args.start))
    t0 = time.time()
    model.train(data=str(data_yaml), imgsz=args.imgsz, epochs=args.epochs, batch=args.batch,
                device=device, seed=args.seed, deterministic=True, patience=args.epochs,
                workers=args.workers, cache=False, project=str(runs), name=name, exist_ok=True,
                plots=True, verbose=True, **STRONG_AUG, **opt)
    minutes = (time.time() - t0) / 60
    best = Path(model.trainer.best)
    if not best.exists():
        best = Path(model.trainer.save_dir) / "weights" / "last.pt"

    def val(yaml: Path, tag: str):
        m = YOLO(str(best)).val(data=str(yaml), split="val", imgsz=args.imgsz, batch=args.batch,
                                device=device, plots=False, verbose=False, project=str(runs),
                                name=f"{name}_{tag}", exist_ok=True)
        return float(m.box.mp), float(m.box.mr), float(m.box.map50), float(m.box.map)

    cp, cr, cm50, cm = val(data_yaml, "carla_val")
    gp, gr, gm50, _ = val(gtsdb_yaml, "gtsdb_val")
    row = {"run": name, "setting": args.setting,
           "train_set": "carla_full train" + (" + gtsdb train" if args.setting == "mixed" else ""),
           "start_weights": args.start.as_posix(), "epochs": args.epochs, "lr0": args.lr0 or "auto",
           "batch": args.batch, "imgsz": args.imgsz, "train_minutes": round(minutes, 1),
           "carla_val_precision": round(cp, 4), "carla_val_recall": round(cr, 4),
           "carla_val_mAP50": round(cm50, 4), "carla_val_mAP50-95": round(cm, 4),
           "gtsdb_val_precision": round(gp, 4), "gtsdb_val_recall": round(gr, 4),
           "gtsdb_val_mAP50": round(gm50, 4), "gpu": gpu, "weights": best.as_posix(),
           "notes": "ultralytics val (precision/recall at the best-F1 confidence); best epoch picked on "
                    "CARLA val; CARLA test not used"}
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    new = not args.csv.exists()
    with open(args.csv, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)
    print(f"\n{name}: {minutes:.1f} min. CARLA val P={cp:.3f} R={cr:.3f} mAP50={cm50:.3f}; "
          f"GTSDB val P={gp:.3f} R={gr:.3f} mAP50={gm50:.3f}. Weights: {best}")


if __name__ == "__main__":
    main()
