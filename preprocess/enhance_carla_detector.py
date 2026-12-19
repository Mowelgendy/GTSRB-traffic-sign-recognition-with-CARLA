"""Does frame enhancement help the DETECTOR on CARLA frames? (issue M1-07, step 3)

Run from the repository root:

    python -m preprocess.enhance_carla_detector --carla ..\\datasets\\carla_full --split val --weights detector\\weights\\r1_mixed.pt
    python -m preprocess.enhance_carla_detector --carla ..\\datasets\\carla_extra\\carla_extra --split extra_val --weights detector\\weights\\r1_mixed.pt --tag _extra_val
    python -m preprocess.enhance_carla_detector --help

For every frame of the split (also the frames without a sign):
  plain     : detect(frame)
  enhanced  : detect(enhance_frame(frame))
Same detector, same threshold (common/interface.py DETECTION_THRESHOLD, 0.10), so the only difference is
the enhancement. A frame that enhance_frame leaves untouched gives identical detections.

Matching (as in detector/evaluate.py): detections highest score first, each takes the unmatched label box
with the highest IoU of at least 0.5. Label boxes are all boxes of boxes.csv (GTSRB classes, speed limit 40,
90 and untyped plates), because the detector has one class.
  headline recall   : label boxes 16 px wide or more (the size the carla_full labels were made with)
  separate line     : label boxes narrower than 16 px
  false boxes/image : detections that match no label box, over all frames of the split
  fixed = found enhanced, missed plain       broken = found plain, missed enhanced

Only val splits are allowed (val, extra_val): train is not a fair test and test is reserved.
The classifier is not used here (step 2 measures it: preprocess/enhance_carla_crops.py).

Outputs (md5 of the weights and the config in the header comment lines):
    report/results/m1_enhance_carla_detector<tag>.csv      by weather: recall plain/enhanced, fixed, broken, false boxes
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ALLOWED_SPLITS = ("val", "extra_val")
WEATHERS = ["clear", "cloudy", "rain", "dusk", "night"]
MIN_READABLE = 16
RESULTS = Path("report/results")


def md5(path: Path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def read_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit(f"Could not read image {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a[0], a[1], a[0] + a[2], a[1] + a[3]
    bx1, by1, bx2, by2 = b[0], b[1], b[0] + b[2], b[1] + b[3]
    iw, ih = max(0, min(ax2, bx2) - max(ax1, bx1)), max(0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def match(gt: list[tuple], dets: list) -> tuple[list[bool], int]:
    """gt: list of (x, y, w, h); dets: Box list, best first. Returns (found flag per gt box, false boxes)."""
    found, false_boxes = [False] * len(gt), 0
    for d in dets:
        best, best_iou = -1, 0.5
        for i, g in enumerate(gt):
            if not found[i]:
                v = iou((d.x, d.y, d.w, d.h), g)
                if v >= best_iou:
                    best, best_iou = i, v
        if best >= 0:
            found[best] = True
        else:
            false_boxes += 1
    return found, false_boxes


def main() -> None:
    p = argparse.ArgumentParser(description="Detector on CARLA frames, with and without frame enhancement.")
    p.add_argument("--carla", type=Path, required=True, help="dataset folder (carla_full or carla_extra root)")
    p.add_argument("--split", default="val", help=f"one of {ALLOWED_SPLITS} (default: val)")
    p.add_argument("--weights", type=Path, required=True, help="detector weights, e.g. detector/weights/r1_mixed.pt")
    p.add_argument("--tag", default="", help="added to the output file name, e.g. _extra_val")
    args = p.parse_args()
    if args.split not in ALLOWED_SPLITS:
        raise SystemExit(f"--split must be one of {ALLOWED_SPLITS}: train is not a fair test and test is reserved.")
    if not args.weights.exists():
        raise SystemExit(f"{args.weights} not found")
    os.environ["DETECTOR_WEIGHTS"] = str(args.weights.resolve())  # read by detector.infer when it is imported

    from detector.infer import detect, load_model
    from preprocess import enhance as enh
    from common.interface import DETECTION_THRESHOLD
    load_model()

    with open(args.carla / "frames.csv", newline="") as f:
        frames = [r for r in csv.DictReader(f) if r["split"] == args.split]
    with open(args.carla / "boxes.csv", newline="") as f:
        gts = defaultdict(list)
        for r in csv.DictReader(f):
            if r["split"] == args.split:
                gts[r["image"]].append((int(r["box_x"]), int(r["box_y"]), int(r["box_w"]), int(r["box_h"])))
    print(f"{args.split}: {len(frames)} frames, {sum(len(v) for v in gts.values())} label boxes; "
          f"weights md5 {md5(args.weights)}; detection threshold {DETECTION_THRESHOLD}")

    stats = defaultdict(lambda: defaultdict(float))  # (weather) -> counters
    t0 = time.time()
    for i, fr in enumerate(frames, 1):
        frame = read_rgb(args.carla / fr["image"])
        frame2, info = enh.enhance_frame(frame)
        changed = bool(info["applied"])
        gt = gts.get(fr["image"], [])
        dets_a = detect(frame)
        found_a, fa_a = match(gt, dets_a)
        found_b, fa_b = match(gt, detect(frame2) if changed else dets_a)  # untouched frame: same detections
        for key in ("all", fr["weather"], "enhanced frames only" if changed else None):
            if key is None:
                continue
            s = stats[key]
            s["frames"] += 1
            s["false_plain"] += fa_a
            s["false_enh"] += fa_b
            for g, a, b in zip(gt, found_a, found_b):
                grp = "n" if g[2] >= MIN_READABLE else "small_n"
                s[grp] += 1
                s[grp.replace("n", "found_plain")] += a
                s[grp.replace("n", "found_enh")] += b
                s[grp.replace("n", "fixed")] += (not a) and b
                s[grp.replace("n", "broken")] += a and (not b)
        if i % 100 == 0:
            print(f"  {i}/{len(frames)} frames", flush=True)
    print(f"done in {time.time() - t0:.0f} s")

    cols = ["weather", "frames", "boxes_16px", "recall_plain", "recall_enhanced", "fixed", "broken",
            "boxes_under_16px", "small_recall_plain", "small_recall_enhanced", "false_per_image_plain", "false_per_image_enhanced"]
    order = ["all"] + WEATHERS + ["enhanced frames only"]
    out = RESULTS / f"m1_enhance_carla_detector{args.tag}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)

    def rate(a, b):
        return round(a / b, 4) if b else ""

    with open(out, "w", newline="", encoding="utf-8") as f:
        f.write(f"# split {args.split}; detector {args.weights.name} md5 {md5(args.weights)}; threshold {DETECTION_THRESHOLD}; "
                f"recall counts label boxes {MIN_READABLE} px wide or more\n")
        f.write(f"# enhancement config {enh.CONFIG_PATH.name}: {json.dumps(enh.CONFIG, sort_keys=True)}\n")
        w = csv.writer(f)
        w.writerow(cols)
        print(f"\n{'group':<22}{'frames':>7}{'boxes':>7}{'recall plain':>14}{'recall enh':>12}{'fixed':>7}{'broken':>8}{'false/img plain':>17}{'enh':>7}")
        for key in order:
            s = stats.get(key)
            if not s:
                continue
            n, sn = int(s["n"]), int(s["small_n"])
            w.writerow([key, int(s["frames"]), n, rate(s["found_plain"], n), rate(s["found_enh"], n), int(s["fixed"]),
                        int(s["broken"]), sn, rate(s["small_found_plain"], sn), rate(s["small_found_enh"], sn),
                        round(s["false_plain"] / s["frames"], 3), round(s["false_enh"] / s["frames"], 3)])
            print(f"{key:<22}{int(s['frames']):>7}{n:>7}{(s['found_plain'] / n if n else 0):>14.3f}{(s['found_enh'] / n if n else 0):>12.3f}"
                  f"{int(s['fixed']):>7}{int(s['broken']):>8}{s['false_plain'] / s['frames']:>17.3f}{s['false_enh'] / s['frames']:>7.3f}")
    print("\nwrote", out)


if __name__ == "__main__":
    main()
