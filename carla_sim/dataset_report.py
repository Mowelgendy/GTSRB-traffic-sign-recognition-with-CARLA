"""Dataset report and counting rules for the CARLA dataset (issue M3-05).

No CARLA server needed. Run from the repository root:

    python -m carla_sim.dataset_report                       # data/carla_full
    python -m carla_sim.dataset_report --classify            # also the classifier check (needs torch + best.pt)

Reads the dataset only. collect.py, common/ and the files of the dataset zip are not changed.
Writes:

    report/results/m3_dataset_frames.csv           frames and sign boxes per split, weather and map
    report/results/m3_dataset_by_class.csv         sign boxes per split, weather, class group and shape
    report/results/m3_dataset_by_distance.csv      sign boxes per split, class group and distance bin
    report/results/m3_sign_width_carla_vs_gtsrb.csv  sign widths in pixels, CARLA against GTSRB
    report/results/m3_not_in_gtsrb_confidence.csv  (with --classify) classifier answers for those signs
    report/figures/m3_crops_by_weather.png         16 sample crops per weather type
    DATA/boxes.csv                                 one row per labeled box, with the marking columns
    DATA/crops_not_in_gtsrb/*.png                  crops of the boxes that have no GTSRB class

Counting rules (also in carla_sim/README.md):
- Every line of a label file is one sign box. A box with a row in crops_index.csv has a GTSRB class.
- A box without such a row is "not in GTSRB": speed limit 40, speed limit 90 or a plate without a
  CARLA type. The dataset does not say which of the three, so they are one group (in_gtsrb = 0).
  Their distance is not known either (distance bin "unknown").
- too_small = 1 for a box narrower than 12 px. collect.py never labels a sign narrower than 16 px,
  so the count is 0 in this dataset.
- A class with fewer than 100 crops in a split is marked "indicative" in that split.
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from carla_sim.check_dataset import read_labels
from carla_sim.collect import DEFAULT_OUT, read_csv
from common.interface import CLASSIFICATION_THRESHOLD, Box
from common.utils import crop_with_margin

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS = REPO_ROOT / "report" / "results"
FIGURES = REPO_ROOT / "report" / "figures"
SPLITS_DIR = REPO_ROOT / "classifier" / "splits"

SPLITS = ["train", "val", "test"]
WEATHERS = ["clear", "cloudy", "rain", "dusk", "night"]
NOT_IN_GTSRB = "not in GTSRB (40, 90 or untyped)"
NAMES = {1: "1 Speed limit 30", 2: "2 Speed limit 50", 3: "3 Speed limit 60", 13: "13 Yield", 14: "14 Stop"}
DISTANCE_BINS = [(5, 10, "5-10 m"), (10, 20, "10-20 m"), (20, 30, "20-30 m"), (30, 1e9, "over 30 m")]
SIZE_BINS = [(0, 12, "under 12 px"), (12, 16, "12-16 px"), (16, 24, "16-24 px"), (24, 48, "24-48 px"),
             (48, 1e9, "48 px or more")]
TOO_SMALL = 12      # pixels
INDICATIVE = 100    # crops
TILE, PER_ROW = 80, 16
BOX_COLUMNS = ["image", "split", "weather", "map", "group", "class_id", "in_gtsrb", "shape", "distance_m",
               "distance_bin", "box_x", "box_y", "box_w", "box_h", "too_small", "crop_path"]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=DEFAULT_OUT.parent / "carla_full",
                    help="dataset folder (default: data/carla_full)")
    ap.add_argument("--classify", action="store_true",
                    help="run the classifier on the not-in-GTSRB crops (needs torch and classifier/weights/best.pt)")
    ap.add_argument("--seed", type=int, default=42, help="seed for the sample crops of the figure (default: 42)")
    return ap.parse_args()


def bin_of(value: float, bins) -> str:
    return next(name for low, high, name in bins if low <= value < high)


def build_boxes(data: Path) -> list[dict]:
    """One row per labeled box. Crops the boxes without a GTSRB class into crops_not_in_gtsrb/."""
    frames = read_csv(data / "frames.csv")
    if not frames:
        sys.exit(f"{data / 'frames.csv'} is missing. Unzip the dataset into data/ first.")
    crops = defaultdict(dict)
    for row in read_csv(data / "crops_index.csv"):
        crops[row["image"]][tuple(int(row[k]) for k in ("box_x", "box_y", "box_w", "box_h"))] = row
    shapes = {r["crop_path"]: r["shape"] for r in read_csv(data / "crops_extra.csv")}
    out_dir = data / "crops_not_in_gtsrb"
    out_dir.mkdir(exist_ok=True)

    rows = []
    for frame in frames:
        label = (data / frame["image"].replace("images/", "labels/", 1)).with_suffix(".txt")
        image = None
        for number, (x, y, w, h) in enumerate(read_labels(label, 1280, 720)):
            row = {"image": frame["image"], "split": frame["split"], "weather": frame["weather"],
                   "map": frame["map"], "box_x": x, "box_y": y, "box_w": w, "box_h": h,
                   "too_small": int(w < TOO_SMALL)}
            crop = crops[frame["image"]].get((x, y, w, h))
            if crop is not None:
                distance = float(crop["distance_m"])
                row.update(group=NAMES.get(int(crop["class_id"]), crop["class_id"]), class_id=crop["class_id"],
                           in_gtsrb=1, shape=shapes.get(crop["crop_path"], ""), distance_m=crop["distance_m"],
                           distance_bin=bin_of(distance, DISTANCE_BINS) if distance >= 5 else "under 5 m",
                           crop_path=crop["crop_path"])
            else:
                if image is None:
                    image = cv2.imread(str(data / frame["image"]))
                path = f"crops_not_in_gtsrb/{Path(frame['image']).stem}_{number}.png"
                if not (data / path).exists():
                    cv2.imwrite(str(data / path), crop_with_margin(image, Box(x, y, w, h, 1.0)))
                row.update(group=NOT_IN_GTSRB, class_id="", in_gtsrb=0, shape="unknown", distance_m="",
                           distance_bin="unknown", crop_path=path)
            rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def group_order(group: str) -> tuple:
    return (group == NOT_IN_GTSRB, int(group.split()[0]) if group[0].isdigit() else 99, group)


def tables(boxes: list[dict], frames: list[dict]) -> dict[str, list[dict]]:
    out = {}
    empty = Counter()
    per_frame = Counter(b["image"] for b in boxes)
    for f in frames:
        empty[(f["split"], f["weather"], f["map"])] += per_frame[f["image"]] == 0
    count = Counter((f["split"], f["weather"], f["map"]) for f in frames)
    signs = Counter((b["split"], b["weather"], b["map"]) for b in boxes)
    out["frames"] = [{"split": s, "weather": w, "map": m, "frames": n, "frames_without_sign": empty[(s, w, m)],
                      "sign_boxes": signs[(s, w, m)]}
                     for (s, w, m), n in sorted(count.items(), key=lambda kv: (SPLITS.index(kv[0][0]),
                                                                              WEATHERS.index(kv[0][1]), kv[0][2]))]
    crops_per_split = Counter((b["split"], b["group"]) for b in boxes if b["in_gtsrb"])
    by_class = Counter((b["split"], b["weather"], b["group"], b["shape"]) for b in boxes)
    out["by_class"] = [{"split": s, "weather": w, "group": g, "shape": sh, "sign_boxes": n,
                        "too_small": sum(1 for b in boxes if (b["split"], b["weather"], b["group"], b["shape"])
                                         == (s, w, g, sh) and b["too_small"]),
                        "note": "indicative (under 100 in this split)" if g != NOT_IN_GTSRB
                        and crops_per_split[(s, g)] < INDICATIVE else ""}
                       for (s, w, g, sh), n in sorted(by_class.items(), key=lambda kv: (
                           SPLITS.index(kv[0][0]), WEATHERS.index(kv[0][1]), group_order(kv[0][2]), kv[0][3]))]
    by_distance = Counter((b["split"], b["group"], b["distance_bin"]) for b in boxes)
    order = [name for _, _, name in DISTANCE_BINS] + ["under 5 m", "unknown"]
    out["by_distance"] = [{"split": s, "group": g, "distance_bin": d, "sign_boxes": n}
                          for (s, g, d), n in sorted(by_distance.items(), key=lambda kv: (
                              SPLITS.index(kv[0][0]), group_order(kv[0][1]), order.index(kv[0][2])))]
    return out


def width_table(boxes: list[dict]) -> list[dict]:
    """Sign width in pixels: CARLA boxes against the GTSRB sign boxes (x2 - x1) of classifier/splits."""
    sets = {f"CARLA {s}": [b["box_w"] for b in boxes if b["split"] == s] for s in SPLITS}
    sets["CARLA all"] = [b["box_w"] for b in boxes]
    for split in SPLITS:
        rows = read_csv(SPLITS_DIR / f"{split}.csv")
        if rows:
            sets[f"GTSRB {split}"] = [int(r["x2"]) - int(r["x1"]) for r in rows]
    table = []
    for name, widths in sets.items():
        if not widths:
            continue
        w = np.array(widths)
        row = {"dataset": name, "signs": len(w), "median_px": int(np.median(w)),
               "p10_px": int(np.percentile(w, 10)), "p90_px": int(np.percentile(w, 90))}
        for low, high, label in SIZE_BINS:
            row[label] = f"{np.mean((w >= low) & (w < high)):.3f}"
        table.append(row)
    return table


def sharpness(path: Path) -> float:
    """Variance of the Laplacian of the crop at classifier size (64 x 64): lower means blurrier."""
    gray = cv2.cvtColor(cv2.resize(cv2.imread(str(path)), (64, 64)), cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def figure(data: Path, boxes: list[dict], seed: int) -> Path:
    rng = random.Random(seed)
    rows = []
    for weather in WEATHERS:
        pool = [b for b in boxes if b["weather"] == weather and b["in_gtsrb"]]
        if not pool:
            continue
        chosen = sorted(rng.sample(pool, min(PER_ROW, len(pool))), key=lambda b: (group_order(b["group"]), b["box_w"]))
        title = np.full((24, PER_ROW * TILE, 3), 255, np.uint8)
        widths = [b["box_w"] for b in pool]
        cv2.putText(title, f"{weather}: {len(pool)} crops, median width {int(np.median(widths))} px "
                    f"(tile = crop enlarged to {TILE} px)", (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        line = np.full((TILE + 16, PER_ROW * TILE, 3), 255, np.uint8)
        for i, b in enumerate(chosen):
            crop = cv2.imread(str(data / b["crop_path"]))
            line[:TILE, i * TILE:(i + 1) * TILE] = cv2.resize(crop, (TILE, TILE), interpolation=cv2.INTER_NEAREST)
            cv2.putText(line, f"c{b['class_id']} {b['box_w']}px", (i * TILE + 3, TILE + 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1)
        rows += [title, line]
    path = FIGURES / "m3_crops_by_weather.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.vstack(rows))
    return path


def classify_not_in_gtsrb(data: Path, boxes: list[dict]) -> list[dict]:
    from classifier.infer import classify  # needs torch and the weights

    out = []
    for b in boxes:
        if b["in_gtsrb"]:
            continue
        crop = cv2.cvtColor(cv2.imread(str(data / b["crop_path"])), cv2.COLOR_BGR2RGB)
        class_id, confidence = classify(crop)
        out.append({"crop_path": b["crop_path"], "split": b["split"], "weather": b["weather"],
                    "predicted_class": class_id, "confidence": f"{confidence:.4f}",
                    "low_confidence": int(confidence < CLASSIFICATION_THRESHOLD)})
    return out


def main() -> None:
    args = parse_args()
    boxes = build_boxes(args.data)
    frames = read_csv(args.data / "frames.csv")
    write_csv(args.data / "boxes.csv", boxes, BOX_COLUMNS)
    for name, rows in tables(boxes, frames).items():
        write_csv(RESULTS / f"m3_dataset_{name}.csv", rows, list(rows[0]))
    widths = width_table(boxes)
    write_csv(RESULTS / "m3_sign_width_carla_vs_gtsrb.csv", widths, list(widths[0]))
    print(f"Figure: {figure(args.data, boxes, args.seed)}")

    print(f"\nFrames: {len(frames)}, sign boxes: {len(boxes)}, "
          f"in GTSRB: {sum(b['in_gtsrb'] for b in boxes)}, not in GTSRB: {sum(1 - b['in_gtsrb'] for b in boxes)}, "
          f"too small (under {TOO_SMALL} px): {sum(b['too_small'] for b in boxes)}")
    print("\nSign boxes per split and group:")
    per = Counter((b["split"], b["group"]) for b in boxes)
    for group in sorted({b["group"] for b in boxes}, key=group_order):
        print(f"  {group:34} " + "  ".join(f"{s} {per[(s, group)]:5d}" for s in SPLITS))
    print("\nSign width in pixels:")
    for row in widths:
        print(f"  {row['dataset']:12} median {row['median_px']:3d}   10%-90%: {row['p10_px']:3d}-{row['p90_px']:3d}"
              f"   under 16 px: {float(row['under 12 px']) + float(row['12-16 px']):.1%}")
    print("\nCrop sharpness per weather (variance of the Laplacian at 64 x 64, lower = blurrier):")
    rng = random.Random(args.seed)
    for weather in WEATHERS:
        pool = [b for b in boxes if b["weather"] == weather and b["in_gtsrb"]]
        values = [sharpness(args.data / b["crop_path"]) for b in rng.sample(pool, min(200, len(pool)))]
        if not values:
            continue
        print(f"  {weather:7} median {np.median(values):7.1f}   ({len(values)} crops)")

    if args.classify:
        rows = classify_not_in_gtsrb(args.data, boxes)
        write_csv(RESULTS / "m3_not_in_gtsrb_confidence.csv", rows, list(rows[0]))
        low = sum(r["low_confidence"] for r in rows)
        print(f"\nNot in GTSRB: {len(rows)} crops, low confidence (under {CLASSIFICATION_THRESHOLD}): "
              f"{low} ({low / len(rows):.1%})")
    print("\nDONE. Tables in report/results/, figure in report/figures/.")


if __name__ == "__main__":
    main()
