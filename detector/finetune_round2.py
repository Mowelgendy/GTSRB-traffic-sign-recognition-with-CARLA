"""Detector round 2: far signs (issue M2-12). GPU needed.

Run from the repository root, after python -m detector.prepare_round2:

    python -m detector.finetune_round2                 # batch 4, workers 2: fits a 4 GB GPU
    python -m detector.finetune_round2 --check         # only checks the files and the GPU
    python -m detector.finetune_round2 --resume        # continue after a stop
    python -m detector.finetune_round2 --help

The recipe is the one of round 1 (finetune_carla.py, setting mixed): start from best_n1280.pt, 40 epochs,
1280 px, seed 42, the strong augmentation of M2-04, optimizer auto, batch 4. Two things change:
- training images: carla_full train + extra_train + GTSDB train (1,500 + 1,200 + 600), typed signs only;
- the epoch is chosen on carla_full val and extra_val together (300 + 600 frames), by ultralytics'
  fitness on typed signs. extra_val is never trained on.
extra_test (Town01) and carla_full test (Town15) are not used.

Writes detector/runs/carla/r2_mixed/ and one row in report/results/m2_carla_round2_runs.csv.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import time
from pathlib import Path

from detector.finetune_carla import SEED, STRONG_AUG

START_MD5 = "747c6d7075fd54bee6b5d65d070c4dbd"  # best_n1280.pt
CSV_PATH = Path("report/results/m2_carla_round2_runs.csv")
EXPECTED = {"full_train": 1500, "extra_train": 1200, "full_val": 300, "extra_val": 600}


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> None:
    data = Path(os.environ.get("DATA_ROOT", "./data"))
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=data / "carla_round2")
    p.add_argument("--gtsdb", type=Path, default=data / "gtsdb_yolo")
    p.add_argument("--start", type=Path, default=Path("detector/weights/best_n1280.pt"))
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--name", default="r2_mixed")
    p.add_argument("--runs-dir", type=Path, default=Path("detector/runs/carla"))
    p.add_argument("--resume", action="store_true", help="continue a stopped run from its last epoch")
    p.add_argument("--check", action="store_true", help="only check the files and the GPU, train nothing")
    args = p.parse_args(argv)

    folders = {k: args.data / "images" / k for k in EXPECTED}
    folders["gtsdb_train"] = args.gtsdb / "images" / "train"
    for name, folder in folders.items():
        n = sum(1 for _ in folder.iterdir()) if folder.is_dir() else 0
        want = EXPECTED.get(name, 600)
        print(f"{name:<12} {n} images")
        if n != want:
            raise SystemExit(f"{folder} should have {want} images. Run python -m detector.prepare_round2 "
                             "(GTSDB: python -m detector.prepare_gtsdb).")
    if not args.start.exists() or md5(args.start) != START_MD5:
        raise SystemExit(f"{args.start} is missing or is not best_n1280.pt (md5 {START_MD5}).")

    import torch
    if not torch.cuda.is_available():
        raise SystemExit("No GPU found by PyTorch. Training on a CPU would take days.")
    gpu = torch.cuda.get_device_name(0)
    print(f"start weights ok, GPU {gpu}")
    if args.check:
        print("CHECK PASSED")
        return
    from ultralytics import YOLO

    runs = args.runs_dir.resolve()
    runs.mkdir(parents=True, exist_ok=True)
    path = lambda k: folders[k].resolve().as_posix()
    yaml = runs / f"{args.name}_data.yaml"
    yaml.write_text("train:\n" + "".join(f"  - \"{path(k)}\"\n" for k in ("full_train", "extra_train", "gtsdb_train"))
                    + "val:\n" + "".join(f"  - \"{path(k)}\"\n" for k in ("full_val", "extra_val"))
                    + "names:\n  0: sign\n", encoding="utf-8")
    t0 = time.time()
    if args.resume:
        model = YOLO(str(runs / args.name / "weights" / "last.pt"))
        model.train(resume=True)
    else:
        if (runs / args.name / "weights" / "last.pt").exists():
            raise SystemExit(f"{runs / args.name} already has weights. Use --resume to continue it, or --name.")
        model = YOLO(str(args.start))
        model.train(data=str(yaml), imgsz=1280, epochs=args.epochs, batch=args.batch, device=0, seed=SEED,
                    deterministic=True, patience=args.epochs, workers=args.workers, cache=False,
                    project=str(runs), name=args.name, exist_ok=True, plots=True, verbose=True, **STRONG_AUG)
    minutes = (time.time() - t0) / 60
    best = Path(model.trainer.best)
    with open(runs / args.name / "results.csv", newline="") as f:
        history = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(f)]
    top = max(history, key=lambda r: float(r["metrics/mAP50-95(B)"]))
    row = {"run": args.name, "train_set": "carla_full train + extra_train + gtsdb train, typed signs only",
           "epoch_chosen_on": "carla_full val + extra_val, typed signs", "start_weights": args.start.name,
           "epochs": args.epochs, "batch": args.batch, "imgsz": 1280, "seed": SEED,
           "train_minutes": round(minutes, 1), "resumed": args.resume,
           "epoch_with_highest_mAP50-95": top["epoch"], "val_mAP50-95": top["metrics/mAP50-95(B)"],
           "gpu": gpu, "weights_md5": md5(best), "weights_bytes": best.stat().st_size}
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    new = not CSV_PATH.exists()
    with open(CSV_PATH, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    print(f"\nDONE in {minutes:.0f} min. Send Joudy these three files:\n  {best}\n"
          f"  {runs / args.name / 'results.csv'}\n  {CSV_PATH.resolve()}\nmd5 of best.pt: {row['weights_md5']}")


if __name__ == "__main__":
    main()
