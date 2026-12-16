"""Check the CARLA dataset and draw the labels, so they can be checked by eye (issue M3-03).

No CARLA server needed. Run from the repository root:

    python -m carla_sim.check_dataset
    python -m carla_sim.check_dataset --data data/carla_test --draw 20

Checks that every image has a label file and a row in frames.csv, that the label values are
valid, that no sign is labeled twice, that every crop belongs to a labeled box and that no
run is in two splits. Draws the boxes on some frames and puts samples of all crops on one
picture, in <data>_check/.
"""
from __future__ import annotations

import argparse
import itertools
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from carla_sim.collect import DEFAULT_OUT, read_csv

TILE = 96
CROPS_PER_ROW = 12


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=DEFAULT_OUT, help="dataset folder (default: data/carla)")
    ap.add_argument("--draw", type=int, default=20, help="number of frames to draw (default: 20)")
    ap.add_argument("--seed", type=int, default=42, help="seed for the choice of frames (default: 42)")
    return ap.parse_args()


def read_labels(path: Path, width: int, height: int) -> list[tuple[int, int, int, int]]:
    """YOLO lines -> pixel boxes (x, y, w, h). Raises ValueError if a line is not valid."""
    boxes = []
    for line in path.read_text().splitlines():
        values = line.split()
        if len(values) != 5 or values[0] != "0":
            raise ValueError(f"bad line '{line}'")
        cx, cy, w, h = (float(v) for v in values[1:])
        if not (0 < w <= 1 and 0 < h <= 1 and cx - w / 2 >= -1e-5 and cy - h / 2 >= -1e-5
                and cx + w / 2 <= 1 + 1e-5 and cy + h / 2 <= 1 + 1e-5):
            raise ValueError(f"box outside the image '{line}'")
        boxes.append((round((cx - w / 2) * width), round((cy - h / 2) * height), round(w * width), round(h * height)))
    return boxes


def overlap(a: tuple, b: tuple) -> float:
    """Intersection over union of two pixel boxes (x, y, w, h)."""
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    inside = max(0, w) * max(0, h)
    return inside / (a[2] * a[3] + b[2] * b[3] - inside)


def check(data: Path) -> tuple[list[str], dict]:
    """Returns (problems, boxes per image)."""
    frames, crops = read_csv(data / "frames.csv"), read_csv(data / "crops_index.csv")
    problems, boxes = [], {}
    if not frames:
        return [f"{data / 'frames.csv'} is missing or empty"], boxes

    splits = defaultdict(set)
    for row in frames:
        splits[row["run_id"]].add(row["split"])
        image = cv2.imread(str(data / row["image"]))
        label = (data / row["image"].replace("images/", "labels/", 1)).with_suffix(".txt")
        if image is None:
            problems.append(f"cannot read {row['image']}")
        elif not label.exists():
            problems.append(f"no label file for {row['image']}")
        else:
            try:
                boxes[row["image"]] = read_labels(label, image.shape[1], image.shape[0])
            except ValueError as err:
                problems.append(f"{label.name}: {err}")
    problems += [f"a sign is labeled twice in {name}" for name, found in boxes.items()
                 if any(overlap(a, b) > 0.7 for a, b in itertools.combinations(found, 2))]
    problems += [f"run {run} is in several splits" for run, names in splits.items() if len(names) > 1]
    listed = {row["image"] for row in frames}
    if len(listed) != len(frames):
        problems.append("frames.csv lists an image twice")
    on_disk = {p.relative_to(data).as_posix() for p in (data / "images").rglob("*.png")}
    problems += [f"not in frames.csv: {name}" for name in sorted(on_disk - listed)]

    for row in crops:
        if not (data / row["crop_path"]).exists():
            problems.append(f"missing crop {row['crop_path']}")
        if tuple(int(row[k]) for k in ("box_x", "box_y", "box_w", "box_h")) not in boxes.get(row["image"], []):
            problems.append(f"{row['crop_path']} has no label line in {row['image']}")

    print("Frames per run:")
    for (split, run), count in sorted(Counter((r["split"], r["run_id"]) for r in frames).items()):
        print(f"  {split:6} {run:28} {count:5d}")
    print(f"Frames: {len(frames)}, without a sign: {sum(1 for b in boxes.values() if not b)}, "
          f"sign boxes: {sum(len(b) for b in boxes.values())}")
    extra = {r["crop_path"]: r for r in read_csv(data / "crops_extra.csv")}
    print("Crops per class and shape:")
    kinds = Counter((int(r["class_id"]), extra.get(r["crop_path"], {}).get("shape", "?")) for r in crops)
    for (class_id, shape), count in sorted(kinds.items()):
        print(f"  class {class_id:2d} {shape:10} {count:5d}")
    distances = [float(r["distance_m"]) for r in crops]
    print("Crops per distance: " + ", ".join(
        f"{low}-{high} m: {sum(low <= d < high for d in distances)}" for low, high in ((0, 15), (15, 30), (30, 60))))
    return problems, boxes


def draw(data: Path, boxes: dict, count: int, seed: int) -> Path:
    out = data.parent / f"{data.name}_check"
    out.mkdir(parents=True, exist_ok=True)
    names = sorted(boxes)
    for name in sorted(random.Random(seed).sample(names, min(count, len(names)))):
        image = cv2.imread(str(data / name))
        for x, y, w, h in boxes[name]:
            cv2.rectangle(image, (x - 2, y - 2), (x + w + 1, y + h + 1), (0, 255, 0), 1)
        cv2.imwrite(str(out / Path(name).name), image)

    per_kind = defaultdict(list)
    for row in read_csv(data / "crops_extra.csv"):
        per_kind[(row["type_id"], row["shape"])].append(row["crop_path"])
    rows = []
    for (type_id, shape), paths in sorted(per_kind.items()):
        chosen = random.Random(seed).sample(paths, min(2 * CROPS_PER_ROW, len(paths)))
        title = np.full((20, CROPS_PER_ROW * TILE, 3), 255, np.uint8)
        cv2.putText(title, f"{type_id} {shape} ({len(paths)})", (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        rows.append(title)
        for start in range(0, len(chosen), CROPS_PER_ROW):
            line = np.full((TILE, CROPS_PER_ROW * TILE, 3), 255, np.uint8)
            for i, path in enumerate(chosen[start:start + CROPS_PER_ROW]):
                crop = cv2.imread(str(data / path))
                if crop is not None:
                    line[:, i * TILE:(i + 1) * TILE] = cv2.resize(crop, (TILE, TILE))
            rows.append(line)
    if rows:
        cv2.imwrite(str(out / "all_crops.png"), np.vstack(rows))
    return out


def main() -> None:
    args = parse_args()
    problems, boxes = check(args.data)
    if boxes:
        print(f"Pictures to look at: {draw(args.data, boxes, args.draw, args.seed)}")
    if problems:
        print("\n".join(f"PROBLEM: {p}" for p in problems[:30]))
        sys.exit(f"CHECK FAILED: {len(problems)} problem(s).")
    print("CHECK PASSED: images, labels, crops and CSV files agree.")


if __name__ == "__main__":
    main()
