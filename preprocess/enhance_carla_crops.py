"""Does frame enhancement help the classifier on CARLA crops? (issue M1-07, step 2)

Run from the repository root:

    python -m preprocess.enhance_carla_crops --carla ..\\datasets\\carla_full --weights classifier\\runs\\ft_carla_cure_synth\\best.pt
    python -m preprocess.enhance_carla_crops --carla ..\\datasets\\carla_extra\\carla_extra --split extra_val --weights ...
    python -m preprocess.enhance_carla_crops --help

For every labeled sign with a GTSRB class (boxes.csv of the split, in_gtsrb = 1):
  plain     : crop the frame with the 10% margin, classify
  enhanced  : enhance the FRAME first (preprocess.enhance.enhance_frame), then crop the same box, classify
The same boxes and the same classifier are used both times, so the only difference is the enhancement.
A frame that enhance_frame leaves untouched gives identical crops, so only enhanced frames can change.

Thresholds of the enhancement are read from preprocess/enhance_config.json (or the file in the
environment variable ENHANCE_CONFIG). To test other thresholds without editing the code:
    $env:ENHANCE_CONFIG = "my_config.json"; python -m preprocess.enhance_carla_crops --tag _myconfig ...

Outcome of a crop = "read": the classifier is right AND its confidence is at least the classification
threshold (0.50, common/interface.py), because that is what the pipeline announces.
  fixed  = not read plain, read enhanced        broken = read plain, not read enhanced

Only val splits are allowed (val, extra_val). train would not be a fair test and test is reserved.

Outputs (the md5 of the weights and the config are written in the CSV header comment lines):
    report/results/m1_enhance_carla_crops<tag>.csv         by weather and class: plain, enhanced, fixed, broken
    report/results/m1_enhance_carla_crops_frames<tag>.csv  every frame: exposure, contrast, what was applied
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from common.interface import CLASSIFICATION_THRESHOLD, Box
from common.utils import crop_with_margin

ALLOWED_SPLITS = ("val", "extra_val")
WEATHERS = ["clear", "cloudy", "rain", "dusk", "night"]
RESULTS = Path("report/results")


def md5(path: Path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def read_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit(f"Could not read image {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def main() -> None:
    p = argparse.ArgumentParser(description="Classifier on CARLA crops, with and without frame enhancement.")
    p.add_argument("--carla", type=Path, required=True, help="dataset folder (carla_full or carla_extra root)")
    p.add_argument("--split", default="val", help=f"one of {ALLOWED_SPLITS} (default: val)")
    p.add_argument("--weights", type=Path, required=True,
                   help="classifier weights, e.g. classifier/runs/ft_carla_cure_synth/best.pt (best_carla.pt)")
    p.add_argument("--threshold", type=float, default=CLASSIFICATION_THRESHOLD)
    p.add_argument("--tag", default="", help="added to the output file names, e.g. _myconfig")
    args = p.parse_args()
    if args.split not in ALLOWED_SPLITS:
        raise SystemExit(f"--split must be one of {ALLOWED_SPLITS}: train is not a fair test and test is reserved.")
    if not args.weights.exists():
        raise SystemExit(f"{args.weights} not found")

    import classifier.infer as clf
    clf.WEIGHTS_PATH = args.weights.resolve()
    clf.load_model()
    from preprocess import enhance as enh

    boxes_path = args.carla / "boxes.csv"
    if not boxes_path.exists():
        raise SystemExit(f"{boxes_path} not found (carla_full: run python -m carla_sim.dataset_report first)")
    with open(boxes_path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == args.split and r["in_gtsrb"] == "1" and r["class_id"] != ""]
    by_image = defaultdict(list)
    for r in rows:
        by_image[r["image"]].append(r)
    print(f"{args.split}: {len(rows)} labeled GTSRB signs in {len(by_image)} frames; weights md5 {md5(args.weights)}")

    plain_crops, enh_crops, meta, frames = [], [], [], []
    t0 = time.time()
    for i, (image, items) in enumerate(sorted(by_image.items()), 1):
        frame = read_rgb(args.carla / image)
        frame2, info = enh.enhance_frame(frame)
        changed = bool(info["applied"])
        frames.append({"image": image, "weather": items[0]["weather"], "map": items[0]["map"],
                       "exposure": info["exposure"], "contrast": info["contrast"],
                       "applied": "+".join(info["applied"]) or "none", "signs": len(items)})
        for r in items:
            box = Box(int(r["box_x"]), int(r["box_y"]), int(r["box_w"]), int(r["box_h"]), 1.0)
            plain_crops.append(crop_with_margin(frame, box))
            enh_crops.append(crop_with_margin(frame2, box))
            meta.append({"weather": r["weather"], "class_id": int(r["class_id"]), "changed": changed,
                         "shape": r.get("shape", ""), "width": int(r["box_w"])})
        if i % 50 == 0:
            print(f"  {i}/{len(by_image)} frames", flush=True)
    plain = clf.classify_batch(plain_crops)
    enhanced = clf.classify_batch(enh_crops)
    print(f"classified {len(meta)} crops twice in {time.time() - t0:.0f} s")

    def outcome(res, m):
        cls, conf = res
        return cls == m["class_id"], conf, cls == m["class_id"] and conf >= args.threshold

    # accumulate by (weather, class) and totals
    groups = defaultdict(lambda: defaultdict(float))
    keys_for = lambda m: [("all", "all"), (m["weather"], "all"), ("all", str(m["class_id"])), (m["weather"], str(m["class_id"]))] + \
                         ([("enhanced frames only", "all")] if m["changed"] else []) + \
                         [("width under 16 px" if m["width"] < 16 else "width 16 px or more", "all")] + \
                         ([(f"shape {m['shape']}", "all")] if m["shape"] else [])
    for m, a, b in zip(meta, plain, enhanced):
        ok_a, conf_a, read_a = outcome(a, m)
        ok_b, conf_b, read_b = outcome(b, m)
        for key in keys_for(m):
            g = groups[key]
            g["n"] += 1
            g["correct_plain"] += ok_a
            g["correct_enh"] += ok_b
            g["read_plain"] += read_a
            g["read_enh"] += read_b
            g["fixed"] += (not read_a) and read_b
            g["broken"] += read_a and (not read_b)
            g["conf_plain"] += conf_a
            g["conf_enh"] += conf_b

    out_dir = RESULTS
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = ["weather", "class_id", "n", "correct_plain", "correct_enhanced", "read_plain", "read_enhanced",
            "fixed", "broken", "mean_conf_plain", "mean_conf_enhanced"]
    extra_groups = [("enhanced frames only", "all"), ("width under 16 px", "all"), ("width 16 px or more", "all")] + \
                   sorted(k for k in groups if k[0].startswith("shape "))
    order = [("all", "all")] + [(w, "all") for w in WEATHERS] + extra_groups
    order += sorted((k for k in groups if k not in order), key=lambda k: (k[0] != "all", k[0], int(k[1]) if k[1] != "all" else -1))
    cfg = json.dumps(enh.CONFIG, sort_keys=True)
    out = out_dir / f"m1_enhance_carla_crops{args.tag}.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        f.write(f"# split {args.split}; classifier {args.weights.name} md5 {md5(args.weights)}; read = right class and confidence >= {args.threshold}\n")
        f.write(f"# enhancement config {enh.CONFIG_PATH.name}: {cfg}\n")
        w = csv.writer(f)
        w.writerow(cols)
        for key in order:
            g = groups.get(key)
            if not g:
                continue
            n = int(g["n"])
            w.writerow([key[0], key[1], n, int(g["correct_plain"]), int(g["correct_enh"]), int(g["read_plain"]),
                        int(g["read_enh"]), int(g["fixed"]), int(g["broken"]),
                        round(g["conf_plain"] / n, 4), round(g["conf_enh"] / n, 4)])
    fout = out_dir / f"m1_enhance_carla_crops_frames{args.tag}.csv"
    with open(fout, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(frames[0]))
        w.writeheader()
        w.writerows(frames)

    print(f"\nframes enhanced: {sum(1 for fr in frames if fr['applied'] != 'none')} of {len(frames)}")
    print(f"{'group':<24}{'n':>6}{'read plain':>12}{'read enh':>10}{'fixed':>7}{'broken':>8}")
    for key in order:
        g = groups.get(key)
        if g and key[1] == "all":
            n = int(g["n"])
            print(f"{key[0]:<24}{n:>6}{g['read_plain'] / n:>12.3f}{g['read_enh'] / n:>10.3f}{int(g['fixed']):>7}{int(g['broken']):>8}")
    print("\nwrote", out, "and", fout)


if __name__ == "__main__":
    main()
