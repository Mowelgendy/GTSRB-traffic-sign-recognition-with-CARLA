"""Round 2 dataset for the detector: typed signs only (issue M2-12).

Run from the repository root (a minute or two, no GPU):

    python -m detector.prepare_round2 --sheet     # first: picture sheets of the untyped boxes, to check by eye
    python -m detector.prepare_round2             # then: writes data/carla_round2/
    python -m detector.prepare_round2 --help

Writes a new folder, data/carla_round2/{images,labels}/{full_train,extra_train,full_val,extra_val}.
The images are hard links to the originals (copies if the disk does not allow links), the labels are
new files. data/carla_full and data/carla_extra are never changed. Also writes the counts to
report/results/m2_carla_round2_labels.csv.

Which boxes are left out: the plates without a CARLA type (one-way, direction boards, backs of signs),
unless the plate is a real yield sign. Every one of them was looked at; the verdicts are in
detector/round2_untyped_review.csv (keep_as_sign = 1 for a real yield sign).
- carla_extra: boxes.csv says which boxes are untyped. Each must have a verdict, or the script stops.
- carla_full: the type was not saved, so the review file is the only source.
Typed boxes are all kept, also those under 16 px in carla_extra: leaving them out would teach the
detector that a far sign is background.

Not opened: extra_test (Town01) and carla_full test (Town15).
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
from collections import Counter
from pathlib import Path

REVIEW = Path("detector/round2_untyped_review.csv")
COUNTS = Path("report/results/m2_carla_round2_labels.csv")
W, H = 1280, 720
PARTS = [("full_train", "carla_full", "train"), ("extra_train", "carla_extra", "extra_train"),
         ("full_val", "carla_full", "val"), ("extra_val", "carla_extra", "extra_val")]


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        raise SystemExit(f"{path} not found (see detector/README.md, Round 2).")
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def box_of(row: dict) -> tuple[int, int, int, int]:
    return tuple(int(float(row[k])) for k in ("box_x", "box_y", "box_w", "box_h"))


def is_untyped(row: dict) -> bool:
    return row["type_id"].replace("traffic.", "") in ("untyped", "unknown")


def line_box(line: str) -> tuple[int, int, int, int]:
    _, cx, cy, w, h = (float(v) for v in line.split())
    return round((cx - w / 2) * W), round((cy - h / 2) * H), round(w * W), round(h * H)


def link(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def draw_sheets(extra: Path, out: Path) -> None:
    """Contact sheets of the untyped boxes of extra_train and extra_val, with some surroundings."""
    import cv2
    import numpy as np

    out.mkdir(parents=True, exist_ok=True)
    rows = read_csv(extra / "boxes.csv")
    for split in ("extra_train", "extra_val"):
        sel = sorted((r for r in rows if r["split"] == split and is_untyped(r)),
                     key=lambda r: (r["image"], box_of(r)))
        tiles, side = [], 130
        for i, r in enumerate(sel):
            img = cv2.imdecode(np.fromfile(str(extra / r["image"]), np.uint8), cv2.IMREAD_COLOR)
            x, y, w, h = box_of(r)
            half = max(w, h) * 0.75 + 3
            cx, cy = x + w / 2, y + h / 2
            crop = img[max(0, int(cy - half)):int(cy + half), max(0, int(cx - half)):int(cx + half)]
            tile = cv2.resize(crop, (side, side), interpolation=cv2.INTER_CUBIC)
            cv2.rectangle(tile, (0, 0), (62, 13), (0, 0, 0), -1)
            cv2.putText(tile, f"{i} {w}px", (2, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 255, 255), 1)
            tiles.append(tile)
        while len(tiles) % 10:
            tiles.append(np.zeros((side, side, 3), np.uint8))
        sheet = np.vstack([np.hstack(tiles[i:i + 10]) for i in range(0, len(tiles), 10)])
        path = out / f"untyped_{split}.png"
        cv2.imencode(".png", sheet)[1].tofile(str(path))
        print(f"{split}: {len(sel)} untyped boxes -> {path}")


def main(argv: list[str] | None = None) -> None:
    data = Path(os.environ.get("DATA_ROOT", "./data"))
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--carla", type=Path, default=data / "carla_full")
    p.add_argument("--extra", type=Path, default=data / "carla_extra")
    p.add_argument("--out", type=Path, default=data / "carla_round2")
    p.add_argument("--review", type=Path, default=REVIEW)
    p.add_argument("--counts", type=Path, default=COUNTS)
    p.add_argument("--sheet", action="store_true", help="only draw the sheets of untyped boxes")
    args = p.parse_args(argv)
    if args.sheet:
        draw_sheets(args.extra, data / "carla_check" / "m2_12")
        return

    review = {(r["dataset"], r["image"], box_of(r)): r for r in read_csv(args.review)}
    untyped = {(r["image"], box_of(r)) for r in read_csv(args.extra / "boxes.csv")
               if r["split"] in ("extra_train", "extra_val") and is_untyped(r)}
    unchecked = [u for u in untyped if ("carla_extra", *u) not in review]
    if unchecked:
        raise SystemExit(f"{len(unchecked)} untyped boxes of carla_extra have no verdict in {args.review}. "
                         "Run --sheet and check them by eye first.")
    marker = args.out / "made_by_prepare_round2.txt"
    if args.out.exists():
        if not marker.exists():
            raise SystemExit(f"{args.out} exists and was not made by this script; nothing was deleted. Use another --out.")
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True)
    marker.write_text("Written by detector/prepare_round2.py. Safe to delete; the originals are elsewhere.\n")

    counts, used = [], set()
    for part, name, split in PARTS:
        root = args.carla if name == "carla_full" else args.extra
        frames = [r["image"] for r in read_csv(root / "frames.csv") if r["split"] == split]
        for kind in ("images", "labels"):
            (args.out / kind / part).mkdir(parents=True, exist_ok=True)
        c = Counter(frames=len(frames))
        for image in frames:
            label = (root / image.replace("images/", "labels/", 1)).with_suffix(".txt")
            keep = []
            for line in label.read_text().splitlines():
                if not line.strip():
                    continue
                c["boxes_before"] += 1
                key = (name, image, line_box(line))
                verdict = review.get(key)
                if verdict:
                    used.add(key)
                    c["untyped"] += 1
                    if verdict["keep_as_sign"] != "1":
                        c["removed"] += 1
                        continue
                    c["real_yield_kept"] += 1
                keep.append(line)
            c["boxes_after"] += len(keep)
            c["frames_without_sign"] += not keep
            link(root / image, args.out / "images" / part / Path(image).name)
            (args.out / "labels" / part / label.name).write_text("".join(k + "\n" for k in keep), newline="\n")
        keys = ("frames", "boxes_before", "untyped", "real_yield_kept", "removed", "boxes_after", "frames_without_sign")
        counts.append({"part": part, "dataset": name, "split": split, **{k: c[k] for k in keys}})
        print(f"{part:<12}" + "  ".join(f"{k} {c[k]}" for k in keys))
    lost = set(review) - used
    if lost:
        raise SystemExit(f"{len(lost)} reviewed boxes were not found in the labels, for example {next(iter(lost))}. "
                         "The dataset is not the one that was reviewed.")
    args.counts.parent.mkdir(parents=True, exist_ok=True)
    with open(args.counts, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(counts[0]))
        w.writeheader()
        w.writerows(counts)
    print(f"Wrote {args.out} and {args.counts}")


if __name__ == "__main__":
    main()
