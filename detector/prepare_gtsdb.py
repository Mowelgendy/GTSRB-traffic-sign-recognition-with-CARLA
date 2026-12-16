"""Convert GTSDB to YOLO format with one class, `sign` (issue M2-01).

Run from the repository root:

    python -m detector.prepare_gtsdb
    python -m detector.prepare_gtsdb --help

Input:  DATA_ROOT/gtsdb/          (DATA_ROOT defaults to ./data)
Output: DATA_ROOT/gtsdb_yolo/{images,labels}/{train,val}/
        DATA_ROOT/gtsdb_yolo/boxes_gtsrb.csv   (every box with its original GTSRB class)
        detector/data_gtsdb.yaml                (dataset file for ultralytics)
        detector/splits/gtsdb_{train,val}.txt   (the split, one image name per line)
        report/figures/m2_gtsdb_check.png       (5 random images with their boxes)

Assumptions (also listed in detector/README.md):
1. Two input layouts are supported, found automatically under DATA_ROOT/gtsdb:
   a) Kaggle "GTSDB_Train_and_Test": Train/ and Test/ folders, each with images/ (JPG)
      and labels/ (YOLO txt whose class is the GTSRB id 0..42). Images without signs
      have no label file.
   b) Official benchmark download: PPM images plus gt.txt with lines
      "00000.ppm;left;top;right;bottom;class_id" (pixels, inclusive corners).
2. Split: the official one. Kaggle Train -> train, Kaggle Test -> val. For the official
   download, gt.txt has no split, so the first 600 images (00000-00599) are train and the
   rest val, which is the official benchmark split. If neither fits, 80/20 by image, seed 42.
3. JPG images are copied unchanged (converting JPG to PNG adds size, not quality).
   PPM images are converted to PNG.
4. Image sizes are read from the image files, never assumed. Boxes are clipped to the
   image; boxes smaller than 1 pixel after clipping are dropped and reported.
5. Images without signs get an empty label file (YOLO uses them as background).
6. The output folder's images/ and labels/ are rebuilt from scratch on every run.
7. Kaggle copy only: the Test labels do NOT use GTSRB ids. They use the position of the
   class in the alphabetically sorted list of folder names "0", "1", "10", "11", ..., "9"
   (a common Keras flow_from_directory artifact). Checked by eye on crops: Test "34" is
   speed limit 70 (GTSRB 4), "28" is turn left ahead (34), "5" is yield (13), "32" is keep
   right (38). The Train labels are real GTSRB ids. boxes_gtsrb.csv gets the corrected ids;
   the detector is not affected (one class). --no-fix-kaggle-test-ids turns this off.
   A class outside 0..42 (one box in Test/00862) keeps its box and gets class -1.
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

SEED = 42
SPLITS = ("train", "val")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".ppm", ".bmp"}
OFFICIAL_TRAIN_COUNT = 600  # GTSDB benchmark: 00000-00599 train, 00600-00899 test
# Kaggle Test label k -> GTSRB id: the k-th name in the string-sorted list "0".."42"
KAGGLE_TEST_TO_GTSRB = [int(n) for n in sorted(str(i) for i in range(43))]
FIX_KAGGLE_TEST_IDS = True


@dataclass
class Sample:
    """One image with its boxes in pixels: (class_id, left, top, right, bottom)."""
    src: Path
    split: str
    boxes: list[tuple[int, float, float, float, float]] = field(default_factory=list)


# ---------------------------------------------------------------- reading the input

def find_kaggle_root(gtsdb_dir: Path) -> Path | None:
    """Folder that holds Train/ and Test/, each with images/ (Kaggle layout)."""
    for train in sorted(gtsdb_dir.rglob("Train")):
        root = train.parent
        if (train / "images").is_dir() and (root / "Test" / "images").is_dir():
            return root
    return None


def image_size(path: Path) -> tuple[int, int]:
    """(width, height) read from the file header."""
    with Image.open(path) as im:
        return im.size


def load_kaggle(root: Path) -> list[Sample]:
    samples = []
    for folder, split in (("Train", "train"), ("Test", "val")):
        for img in sorted((root / folder / "images").iterdir()):
            if img.suffix.lower() not in IMAGE_EXTS:
                continue
            s = Sample(src=img, split=split)
            label = root / folder / "labels" / (img.stem + ".txt")
            if label.exists():
                w, h = image_size(img)
                for line_no, line in enumerate(label.read_text().splitlines(), 1):
                    parts = line.split()
                    if not parts:
                        continue
                    if len(parts) != 5:
                        raise ValueError(f"{label}:{line_no}: expected 5 values, got {line!r}")
                    cls = int(float(parts[0]))
                    if not 0 <= cls < len(KAGGLE_TEST_TO_GTSRB):
                        # e.g. Test/labels/00862.txt has class 100: keep the box (it is
                        # still a sign for the detector), mark the class unknown (-1)
                        print(f"  note: {label.name} line {line_no}: class {cls} is not a "
                              "GTSRB id; box kept, class set to -1")
                        cls = -1
                    elif folder == "Test" and FIX_KAGGLE_TEST_IDS:
                        cls = KAGGLE_TEST_TO_GTSRB[cls]
                    cx, cy, bw, bh = (float(v) for v in parts[1:])
                    s.boxes.append((cls, (cx - bw / 2) * w, (cy - bh / 2) * h,
                                    (cx + bw / 2) * w, (cy + bh / 2) * h))
            samples.append(s)
    return samples


def load_official(gt_file: Path) -> list[Sample]:
    img_dir = gt_file.parent
    images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not images:
        raise FileNotFoundError(f"gt.txt found at {gt_file} but no images next to it")
    by_name = {p.name: Sample(src=p, split="") for p in images}
    for line_no, line in enumerate(gt_file.read_text().splitlines(), 1):
        if not line.strip():
            continue
        parts = line.strip().split(";")
        if len(parts) != 6:
            raise ValueError(f"{gt_file}:{line_no}: expected 6 fields, got {line!r}")
        name, left, top, right, bottom, cls = parts
        if name not in by_name:
            raise FileNotFoundError(f"{gt_file}:{line_no}: image {name} not found")
        # gt.txt corners are inclusive pixel indices, so the right/bottom edge is +1
        by_name[name].boxes.append((int(cls), float(left), float(top),
                                    float(right) + 1, float(bottom) + 1))
    samples = list(by_name.values())
    numbered = all(s.src.stem.isdigit() for s in samples)
    if numbered and len(samples) > OFFICIAL_TRAIN_COUNT:
        for s in samples:
            s.split = "train" if int(s.src.stem) < OFFICIAL_TRAIN_COUNT else "val"
    else:
        split_80_20(samples)
    return samples


def split_80_20(samples: list[Sample]) -> None:
    order = list(range(len(samples)))
    random.Random(SEED).shuffle(order)
    n_train = round(0.8 * len(samples))
    for rank, i in enumerate(order):
        samples[i].split = "train" if rank < n_train else "val"


def load_gtsdb(gtsdb_dir: Path) -> tuple[list[Sample], str]:
    if not gtsdb_dir.is_dir():
        sys.exit(f"GTSDB folder not found: {gtsdb_dir}\n"
                 "Download GTSDB and extract it there (see detector/README.md), "
                 "or set DATA_ROOT.")
    root = find_kaggle_root(gtsdb_dir)
    if root is not None:
        note = ", Test class ids remapped to GTSRB ids" if FIX_KAGGLE_TEST_IDS else ""
        return load_kaggle(root), f"Kaggle layout at {root} (official Train/Test split{note})"
    gt_files = sorted(gtsdb_dir.rglob("gt.txt"))
    if gt_files:
        return load_official(gt_files[0]), f"official layout, {gt_files[0]}"
    sys.exit(f"No known GTSDB layout under {gtsdb_dir}: expected Train/images + Test/images "
             "(Kaggle) or gt.txt next to the images (official download).")


# ---------------------------------------------------------------- writing the output

def to_yolo_line(box, w: int, h: int) -> str | None:
    """Pixel box -> '0 cx cy bw bh' normalized to 0..1, or None if nothing is left."""
    _, l, t, r, b = box
    l, r = max(0.0, min(l, w)), max(0.0, min(r, w))
    t, b = max(0.0, min(t, h)), max(0.0, min(b, h))
    if r - l < 1 or b - t < 1:
        return None
    return f"0 {(l + r) / 2 / w:.6f} {(t + b) / 2 / h:.6f} {(r - l) / w:.6f} {(b - t) / h:.6f}"


def read_rgb(path: Path) -> np.ndarray:
    """RGB uint8 image. imdecode also works with non-ASCII Windows paths."""
    bgr = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise IOError(f"Could not read image {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def write_dataset(samples: list[Sample], out_dir: Path) -> dict:
    for sub in ("images", "labels"):
        if (out_dir / sub).exists():
            shutil.rmtree(out_dir / sub)
        for split in SPLITS:
            (out_dir / sub / split).mkdir(parents=True, exist_ok=True)
    for cache in out_dir.glob("*.cache"):
        cache.unlink()

    stats = {"dropped": 0}
    rows = []
    for s in samples:
        if s.src.suffix.lower() == ".ppm":
            dst = out_dir / "images" / s.split / (s.src.stem + ".png")
            rgb = read_rgb(s.src)
            ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            if not ok:
                raise IOError(f"Could not encode {s.src} as PNG")
            buf.tofile(str(dst))
        else:
            dst = out_dir / "images" / s.split / s.src.name
            shutil.copy2(s.src, dst)
        w, h = image_size(dst)

        lines = []
        for box in s.boxes:
            line = to_yolo_line(box, w, h)
            if line is None:
                stats["dropped"] += 1
                continue
            lines.append(line)
            cls, l, t, r, b = box
            l, t = max(0.0, l), max(0.0, t)
            r, b = min(float(w), r), min(float(h), b)
            rows.append([s.split, dst.name, cls, round(l), round(t), round(r - l), round(b - t)])
        label = out_dir / "labels" / s.split / (s.src.stem + ".txt")
        label.write_text("\n".join(lines) + ("\n" if lines else ""))

    with open(out_dir / "boxes_gtsrb.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "image", "gtsrb_class_id", "x", "y", "w", "h"])
        writer.writerows(rows)
    stats["boxes_csv_rows"] = len(rows)
    return stats


def write_splits(samples: list[Sample], splits_dir: Path, out_dir: Path) -> None:
    splits_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        names = sorted(p.name for p in (out_dir / "images" / split).iterdir())
        (splits_dir / f"gtsdb_{split}.txt").write_text("\n".join(names) + "\n")


def yaml_path(out_dir: Path) -> str:
    """Relative to the repo root when possible, so the committed yaml works for everyone."""
    try:
        return out_dir.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return out_dir.resolve().as_posix()


def write_yaml(yaml_file: Path, out_dir: Path) -> None:
    yaml_file.parent.mkdir(parents=True, exist_ok=True)
    yaml_file.write_text(
        "# GTSDB in YOLO format, one class. Written by detector/prepare_gtsdb.py.\n"
        "# Paths are relative to the repository root: run training from there.\n"
        f"path: {yaml_path(out_dir)}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: sign\n"
    )


# ---------------------------------------------------------------- checks

def count_and_check(out_dir: Path) -> None:
    """Print counts per split; exit with an error if images and labels do not match."""
    ok = True
    print(f"\n{'split':<6} {'images':>7} {'labels':>7} {'boxes':>6} {'no sign':>8}  box width px (min/median/max)")
    for split in SPLITS:
        imgs = {p.stem for p in (out_dir / "images" / split).iterdir()}
        labels = {p.stem for p in (out_dir / "labels" / split).glob("*.txt")}
        n_boxes, empty, widths = 0, 0, []
        for lbl in (out_dir / "labels" / split).glob("*.txt"):
            lines = [ln for ln in lbl.read_text().splitlines() if ln.strip()]
            n_boxes += len(lines)
            empty += not lines
            if lines:
                img = next((out_dir / "images" / split).glob(lbl.stem + ".*"))
                w, _ = image_size(img)
                widths += [float(ln.split()[3]) * w for ln in lines]
        wtxt = (f"{min(widths):.0f} / {np.median(widths):.0f} / {max(widths):.0f}"
                if widths else "-")
        print(f"{split:<6} {len(imgs):>7} {len(labels):>7} {n_boxes:>6} {empty:>8}  {wtxt}")
        if imgs != labels:
            ok = False
            print(f"  MISMATCH in {split}: {len(imgs - labels)} images without a label, "
                  f"{len(labels - imgs)} labels without an image")
    if not ok:
        sys.exit("Image and label counts do not match.")
    print("Image and label counts match.")


def draw_check_figure(out_dir: Path, fig_path: Path, n: int = 5) -> list[str]:
    """Draw n random images that contain signs, with their YOLO boxes, to fig_path."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with_signs = sorted(
        (split, lbl) for split in SPLITS
        for lbl in (out_dir / "labels" / split).glob("*.txt") if lbl.read_text().strip()
    )
    picks = random.Random(SEED).sample(with_signs, min(n, len(with_signs)))
    fig, axes = plt.subplots(1, len(picks), figsize=(4.2 * len(picks), 3.2))
    axes = np.atleast_1d(axes)
    names = []
    for ax, (split, lbl) in zip(axes, picks):
        img_path = next((out_dir / "images" / split).glob(lbl.stem + ".*"))
        rgb = read_rgb(img_path)
        h, w = rgb.shape[:2]
        thick = max(2, w // 300)
        for line in lbl.read_text().splitlines():
            _, cx, cy, bw, bh = (float(v) for v in line.split())
            x0, y0 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
            x1, y1 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
            cv2.rectangle(rgb, (x0, y0), (x1, y1), (255, 0, 0), thick)
        ax.imshow(rgb)
        n_boxes = len(lbl.read_text().splitlines())
        ax.set_title(f"{split}/{img_path.name}  ({n_boxes} sign{'s' * (n_boxes != 1)})", fontsize=9)
        ax.axis("off")
        names.append(f"{split}/{img_path.name}")
    fig.suptitle("GTSDB after conversion: YOLO boxes drawn back on the images", fontsize=11)
    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=110)
    plt.close(fig)
    return names


# ---------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> None:
    data_root = Path(os.environ.get("DATA_ROOT", "./data"))
    parser = argparse.ArgumentParser(
        description="Convert GTSDB to YOLO format with one class 'sign'. Run from the repo root.")
    parser.add_argument("--src", type=Path, default=data_root / "gtsdb",
                        help="GTSDB folder (default: DATA_ROOT/gtsdb)")
    parser.add_argument("--out", type=Path, default=data_root / "gtsdb_yolo",
                        help="output folder (default: DATA_ROOT/gtsdb_yolo)")
    parser.add_argument("--yaml", type=Path, default=Path("detector/data_gtsdb.yaml"),
                        help="dataset yaml to write (default: detector/data_gtsdb.yaml)")
    parser.add_argument("--splits-dir", type=Path, default=Path("detector/splits"),
                        help="where the split lists go (default: detector/splits)")
    parser.add_argument("--figure", type=Path, default=Path("report/figures/m2_gtsdb_check.png"),
                        help="check figure (default: report/figures/m2_gtsdb_check.png)")
    parser.add_argument("--seed", type=int, default=SEED, help="random seed (fixed to 42)")
    parser.add_argument("--no-fix-kaggle-test-ids", action="store_true",
                        help="keep the Kaggle Test class ids as they are (see assumption 7)")
    args = parser.parse_args(argv)
    if args.seed != SEED:
        print(f"Note: the project fixes the seed to {SEED}; using {args.seed} as asked.")
    globals()["SEED"] = args.seed
    globals()["FIX_KAGGLE_TEST_IDS"] = not args.no_fix_kaggle_test_ids
    random.seed(args.seed)
    np.random.seed(args.seed)

    samples, layout = load_gtsdb(args.src)
    n_src_boxes = sum(len(s.boxes) for s in samples)
    print(f"Found {len(samples)} images and {n_src_boxes} boxes: {layout}")

    stats = write_dataset(samples, args.out)
    write_splits(samples, args.splits_dir, args.out)
    write_yaml(args.yaml, args.out)
    count_and_check(args.out)
    if stats["dropped"]:
        print(f"Dropped {stats['dropped']} boxes that were empty after clipping to the image.")

    names = draw_check_figure(args.out, args.figure)
    print(f"\nWrote {args.out}/images and labels, {args.out / 'boxes_gtsrb.csv'} "
          f"({stats['boxes_csv_rows']} boxes)")
    print(f"Wrote {args.yaml} and {args.splits_dir}/gtsdb_{{train,val}}.txt")
    print(f"Check figure: {args.figure}  ({', '.join(names)})")
    print("Open the figure and check by eye that every red box sits on a sign.")


if __name__ == "__main__":
    main()
