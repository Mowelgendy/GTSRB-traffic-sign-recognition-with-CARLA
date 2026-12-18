"""End-to-end pipeline evaluation on GTSDB: detect -> crop -> classify (issue M2-06).

Run from the repository root (CPU is fine, a few minutes):

    python -m detector.pipeline_eval
    python -m detector.pipeline_eval --det-thresholds 0.10 0.15 0.25 0.40 --cls-thresholds 0.35 0.50 0.65
    python -m detector.pipeline_eval --reuse           # reuse saved detections and classifications
    python -m detector.pipeline_eval --help

Writes:
    report/results/m2_pipeline_eval.csv             sweep: end-to-end rate and false alarms per image,
                                                    for both classifiers and every threshold pair
    report/results/m2_pipeline_eval_by_class.csv    found / correct / lost per class group
    report/results/m2_pipeline_eval_falseboxes.csv  unknown signs: false boxes with confidence >= 0.50
    report/results/m2_pipeline_eval_falseboxes_top12.csv  the 12 most confident ones and their class
    report/results/m2_pipeline_eval_speed.csv       ms per image for detect, crop, classify
    report/figures/m2_pipeline_eval.png             end-to-end rate vs false alarms, where signs are lost
    report/figures/m2_pipeline_eval_falseboxes.png  the 12 most confident false boxes
    detector/runs/pipeline_eval/cache.json          detections and classifier outputs (git-ignored)

Method (same steps as detector.pipeline.run_pipeline):
1. The detector runs once per image at score >= 0.001; boxes are turned into integer Box
   objects exactly as detector.infer.detect does. A detection threshold t keeps the boxes with
   score >= t (NMS is greedy by score, so this equals running the detector at t).
2. Every box with score >= the lowest detection threshold is cut with
   common.utils.crop_with_margin and classified with classifier.infer.classify_batch, once per
   classifier. A classification threshold c keeps outputs with confidence >= c.
3. Matching: kept boxes, highest detector score first, each take the unmatched ground-truth
   box with the highest IoU >= 0.5.

Definitions (also in detector/README.md):
- Test set: GTSDB val images that contain at least one sign (235 images, 361 signs); classes
  are the corrected ids in data/gtsdb_yolo/boxes_gtsrb.csv. The one box with class -1 (broken
  label) counts for the detector but not in the end-to-end rate (360 signs).
- found = matched by a kept box. correct = found, confidence >= c and class == true class.
  End-to-end rate = correct / signs.
- A sign is lost in exactly one place: missed by the detector, rejected by the classifier
  (confidence < c, so run_pipeline drops it), or wrongly classified (confidence >= c, wrong class).
- False alarm = a pipeline output (score >= t and confidence >= c) that is not a correct
  detection: either a box on no sign ("unknown sign / background") or a wrong class on a real
  sign. False alarms per image = their number / 235.
- Speed: median ms per image over --speed-images images, single image, warm (3 images of
  warm-up), with the real detect(), crop_with_margin and classify_batch.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import statistics
import time
from pathlib import Path

import numpy as np

from common.interface import Box
from common.utils import crop_with_margin

SEED = 42
IOU_MATCH = 0.5
SPEED_LIMITS = [0, 1, 2, 3, 4, 5, 7, 8]
RESULTS = Path("report/results")
FIGURES = Path("report/figures")
CACHE = Path("detector/runs/pipeline_eval/cache.json")
CLASS_MAP = Path("common/class_map.csv")


# ---------------------------------------------------------------- helpers

def class_names() -> dict[int, str]:
    names = {-1: "unknown (broken label)"}
    with open(CLASS_MAP, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            names[int(row["gtsrb_id"])] = row["name"]
    return names


def read_rgb(path: Path) -> np.ndarray:
    import cv2
    bgr = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise IOError(f"Could not read {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def to_box(x0, y0, x1, y1, score, w, h) -> Box | None:
    """Same conversion as detector.infer.detect: clip, floor the corner, round the size."""
    x0, x1 = min(max(x0, 0.0), w), min(max(x1, 0.0), w)
    y0, y1 = min(max(y0, 0.0), h), min(max(y1, 0.0), h)
    x, y = math.floor(x0), math.floor(y0)
    if x >= w or y >= h:
        return None
    bw = max(1, min(round(x1 - x0), w - x))
    bh = max(1, min(round(y1 - y0), h - y))
    return Box(x=int(x), y=int(y), w=int(bw), h=int(bh), score=float(score))


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def load_ground_truth(boxes_csv: Path) -> dict[str, list[dict]]:
    gt: dict[str, list[dict]] = {}
    with open(boxes_csv, newline="") as f:
        for r in csv.DictReader(f):
            if r["split"] != "val":
                continue
            x, y, w, h = (float(r[k]) for k in ("x", "y", "w", "h"))
            gt.setdefault(r["image"], []).append(
                {"cls": int(r["gtsrb_class_id"]), "box": (x, y, x + w, y + h)})
    return gt


def set_classifier_weights(path: Path) -> None:
    """Point classifier.infer at other weights before its first call (as classifier/evaluate.py)."""
    from classifier import infer
    infer.WEIGHTS_PATH = Path(path)
    infer._model = None


# ---------------------------------------------------------------- detection + classification cache

def build_cache(args, images: list[Path], classifiers: dict[str, Path]) -> dict:
    import torch
    from ultralytics import YOLO
    from detector.infer import DEFAULT_IMGSZ

    yolo = YOLO(str(args.weights))
    train_args = (getattr(yolo, "ckpt", None) or {}).get("train_args", {}) or {}
    imgsz = args.imgsz or int(train_args.get("imgsz", DEFAULT_IMGSZ))
    device = 0 if torch.cuda.is_available() else "cpu"
    low = min(args.det_thresholds)
    print(f"Detector {args.weights} at imgsz {imgsz} on {len(images)} images...", flush=True)

    boxes, crops = {}, []
    for i, img in enumerate(images, 1):
        rgb = read_rgb(img)
        h, w = rgb.shape[:2]
        r = yolo.predict(np.ascontiguousarray(rgb[:, :, ::-1]), imgsz=imgsz, conf=0.001,
                         max_det=300, device=device, verbose=False)[0]
        xyxy = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else np.zeros((0, 4))
        conf = r.boxes.conf.cpu().numpy() if r.boxes is not None else np.zeros(0)
        lst = []
        for (x0, y0, x1, y1), s in sorted(zip(xyxy.tolist(), conf.tolist()), key=lambda q: -q[1]):
            b = to_box(x0, y0, x1, y1, s, w, h)
            if b is None:
                continue
            rec = {"x": b.x, "y": b.y, "w": b.w, "h": b.h, "score": b.score, "crop": -1}
            if s >= low:
                c = crop_with_margin(rgb, b)
                if c.size:
                    rec["crop"] = len(crops)
                    crops.append(c)
            lst.append(rec)
        boxes[img.name] = lst
        if i % 50 == 0 or i == len(images):
            print(f"  detected {i}/{len(images)}", flush=True)

    from classifier import infer
    cls_out = {}
    for name, path in classifiers.items():
        set_classifier_weights(path)
        print(f"Classifying {len(crops)} crops with {name} ({path})...", flush=True)
        cls_out[name] = [[int(c), float(p)] for c, p in infer.classify_batch(crops)]
    return {"weights": str(args.weights), "imgsz": imgsz, "low": low,
            "classifiers": {k: str(v) for k, v in classifiers.items()},
            "boxes": boxes, "cls": cls_out}


# ---------------------------------------------------------------- evaluation of one setting

def evaluate_setting(cache: dict, gt: dict, clf: str, t_det: float, t_cls: float) -> dict:
    out = cache["cls"][clf]
    signs, outputs = [], []
    for name, g in gt.items():
        kept = [b for b in cache["boxes"].get(name, []) if b["score"] >= t_det]
        taken = [False] * len(g)
        for b in kept:  # already sorted by score
            bb = (b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"])
            ious = [iou(bb, gi["box"]) for gi in g]
            cand = [(v, j) for j, v in enumerate(ious) if v >= IOU_MATCH and not taken[j]]
            cls, conf = out[b["crop"]] if b["crop"] >= 0 else (-1, 0.0)
            j = max(cand)[1] if cand else -1
            if j >= 0:
                taken[j] = True
            outputs.append({"image": name, "box": b, "gt": j, "gt_cls": g[j]["cls"] if j >= 0 else None,
                            "cls": cls, "conf": conf, "out": conf >= t_cls})
        matched = {(o["image"], o["gt"]): o for o in outputs if o["image"] == name and o["gt"] >= 0}
        for j, gi in enumerate(g):
            o = matched.get((name, j))
            if o is None:
                where = "missed by detector"
            elif o["conf"] < t_cls:
                where = "rejected by classifier"
            elif o["cls"] != gi["cls"]:
                where = "wrong class"
            else:
                where = "correct"
            signs.append({"image": name, "cls": gi["cls"], "found": o is not None, "where": where,
                          "pred_cls": o["cls"] if o else None, "conf": o["conf"] if o else None})

    scored = [s for s in signs if s["cls"] >= 0]
    n_img = len(gt)
    fa_bg = sum(o["out"] and o["gt"] < 0 for o in outputs)
    fa_wrong = sum(o["out"] and o["gt"] >= 0 and o["cls"] != o["gt_cls"] for o in outputs)
    res = {
        "classifier": clf, "det_threshold": t_det, "cls_threshold": t_cls,
        "signs": len(scored), "images": n_img,
        "found": sum(s["found"] for s in scored),
        "correct": sum(s["where"] == "correct" for s in scored),
        "missed_by_detector": sum(s["where"] == "missed by detector" for s in scored),
        "rejected_by_classifier": sum(s["where"] == "rejected by classifier" for s in scored),
        "wrong_class": sum(s["where"] == "wrong class" for s in scored),
        "false_alarms_unknown": fa_bg, "false_alarms_wrong_class": fa_wrong,
    }
    res["detector_recall"] = res["found"] / max(res["signs"], 1)
    res["end_to_end_rate"] = res["correct"] / max(res["signs"], 1)
    res["false_alarms_per_image"] = (fa_bg + fa_wrong) / max(n_img, 1)
    res["_signs"], res["_outputs"] = signs, outputs
    return res


def by_class(res: dict, names: dict) -> list[dict]:
    groups = [("Stop", [14]), ("Yield", [13])] + [(names[c], [c]) for c in SPEED_LIMITS]
    groups += [("all speed limits", SPEED_LIMITS),
               ("all other classes", [c for c in names if c >= 0 and c not in SPEED_LIMITS + [13, 14]]),
               ("all signs", [c for c in names if c >= 0])]
    rows = []
    for label, ids in groups:
        sel = [s for s in res["_signs"] if s["cls"] in ids]
        if not sel:
            continue
        n = len(sel)
        k = lambda w: sum(s["where"] == w for s in sel)
        rows.append({"classifier": res["classifier"], "det_threshold": res["det_threshold"],
                     "cls_threshold": res["cls_threshold"], "group": label, "signs": n,
                     "found": sum(s["found"] for s in sel), "correct": k("correct"),
                     "end_to_end_rate": round(k("correct") / n, 4),
                     "missed_by_detector": k("missed by detector"),
                     "rejected_by_classifier": k("rejected by classifier"),
                     "wrong_class": k("wrong class")})
    return rows


# ---------------------------------------------------------------- speed

def measure_speed(images: list[Path], n: int, device_label: str) -> dict:
    from classifier import infer as clf
    from detector import infer as det

    det.load_model()
    clf.load_model()
    t_det, t_crop, t_cls = [], [], []
    for i, img in enumerate(images[:n + 3]):
        rgb = read_rgb(img)
        a = time.perf_counter()
        boxes = det.detect(rgb)
        b = time.perf_counter()
        crops = [c for c in (crop_with_margin(rgb, bx) for bx in boxes) if c.size]
        c = time.perf_counter()
        if crops:
            clf.classify_batch(crops)
        d = time.perf_counter()
        if i >= 3:
            t_det.append((b - a) * 1000)
            t_crop.append((c - b) * 1000)
            t_cls.append((d - c) * 1000)
    med = statistics.median
    return {"device": device_label, "images": len(t_det), "detect_ms": round(med(t_det), 1),
            "crop_ms": round(med(t_crop), 2), "classify_ms": round(med(t_cls), 1),
            "total_ms": round(med([x + y + z for x, y, z in zip(t_det, t_crop, t_cls)]), 1)}


# ---------------------------------------------------------------- figures

def draw_main(rows: list[dict], fig_path: Path, clf_names: list[str]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5.2), gridspec_kw={"width_ratios": [1.2, 1]})
    styles = {clf_names[0]: "-", clf_names[-1]: "--"}
    colors = {0.35: "#54A24B", 0.50: "#4C78A8", 0.65: "#E45756"}
    for clf in clf_names:
        for tc in sorted({r["cls_threshold"] for r in rows}):
            sel = sorted([r for r in rows if r["classifier"] == clf and r["cls_threshold"] == tc],
                         key=lambda r: r["det_threshold"])
            if not sel:
                continue
            xs = [r["false_alarms_per_image"] for r in sel]
            ys = [r["end_to_end_rate"] for r in sel]
            a1.plot(xs, ys, styles.get(clf, ":"), marker="o", color=colors.get(tc, "gray"),
                    label=f"{clf}, cls {tc:.2f}")
            if clf == clf_names[0]:
                for r in sel:
                    a1.annotate(f"det {r['det_threshold']:.2f}",
                                (r["false_alarms_per_image"], r["end_to_end_rate"]),
                                textcoords="offset points", xytext=(4, -10), fontsize=7, color="gray")
    a1.set_xlabel("false alarms per image")
    a1.set_ylabel("end-to-end rate (found and correctly named)")
    a1.set_title("Threshold sweep on GTSDB val images with signs", fontsize=10)
    a1.grid(alpha=0.3)
    a1.legend(fontsize=8)

    main = sorted([r for r in rows if r["classifier"] == clf_names[0] and abs(r["cls_threshold"] - 0.5) < 1e-9],
                  key=lambda r: r["det_threshold"])
    x = np.arange(len(main))
    parts = [("correct", "#54A24B"), ("wrong_class", "#B279A2"),
             ("rejected_by_classifier", "#F58518"), ("missed_by_detector", "#E45756")]
    bottom = np.zeros(len(main))
    for key, col in parts:
        vals = np.array([r[key] for r in main], dtype=float)
        a2.bar(x, vals, bottom=bottom, color=col, label=key.replace("_", " "))
        for xi, v, b0 in zip(x, vals, bottom):
            if v >= 8:
                a2.text(xi, b0 + v / 2, str(int(v)), ha="center", va="center", fontsize=8, color="white")
        bottom += vals
    a2.set_xticks(x, [f"det {r['det_threshold']:.2f}" for r in main])
    a2.set_ylabel(f"signs (of {main[0]['signs'] if main else 0})")
    a2.set_title(f"Where signs are lost ({clf_names[0]}, cls threshold 0.50)", fontsize=10)
    a2.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=110)
    plt.close(fig)


def draw_falseboxes(items: list[dict], gtsdb_images: Path, names: dict, fig_path: Path) -> None:
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 6, figsize=(18, 6.6))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, it in zip(axes.ravel(), items):
        rgb = read_rgb(gtsdb_images / it["image"])
        h, w = rgb.shape[:2]
        b = it["box"]
        cx, cy = b["x"] + b["w"] / 2, b["y"] + b["h"] / 2
        half = max(40, 2.0 * max(b["w"], b["h"]))
        X0, Y0 = int(max(0, cx - half)), int(max(0, cy - half))
        X1, Y1 = int(min(w, cx + half)), int(min(h, cy + half))
        crop = rgb[Y0:Y1, X0:X1].copy()
        cv2.rectangle(crop, (b["x"] - X0, b["y"] - Y0), (b["x"] + b["w"] - X0, b["y"] + b["h"] - Y0),
                      (255, 0, 0), 2)
        ax.imshow(crop)
        ax.set_title(f"{it['image']}  det {b['score']:.2f}\n-> {names.get(it['cls'], '?')[:30]} "
                     f"({it['conf']:.2f})", fontsize=8)
    fig.suptitle("The 12 most confident false boxes (no ground-truth sign) and the class the "
                 "classifier gives them", fontsize=11)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> None:
    data_root = Path(os.environ.get("DATA_ROOT", "./data"))
    p = argparse.ArgumentParser(
        description="End-to-end evaluation of detect -> crop -> classify on GTSDB val images with "
                    "signs: where signs are lost, threshold sweep, unknown signs, two classifiers, speed. "
                    "Run from the repo root.")
    p.add_argument("--weights", type=Path, default=Path("detector/weights/best.pt"), help="detector weights")
    p.add_argument("--imgsz", type=int, default=None, help="default: size the detector was trained at")
    p.add_argument("--classifier", type=Path, default=Path("classifier/weights/best.pt"),
                   help="final classifier weights (default: classifier/weights/best.pt = best_carla)")
    p.add_argument("--classifier-old", type=Path, default=Path("classifier/weights/best_gtsrb.pt"),
                   help="old classifier for the comparison (default: classifier/weights/best_gtsrb.pt)")
    p.add_argument("--det-thresholds", type=float, nargs="+", default=[0.10, 0.15, 0.25, 0.40])
    p.add_argument("--cls-thresholds", type=float, nargs="+", default=[0.35, 0.50, 0.65])
    p.add_argument("--main", type=float, nargs=2, default=[0.40, 0.50], metavar=("DET", "CLS"),
                   help="thresholds of the main table (default: the current defaults 0.40 0.50)")
    p.add_argument("--gtsdb", type=Path, default=data_root / "gtsdb_yolo")
    p.add_argument("--reuse", action="store_true", help="reuse detector/runs/pipeline_eval/cache.json")
    p.add_argument("--speed-images", type=int, default=30, help="images for the speed test (default 30)")
    p.add_argument("--no-speed", action="store_true")
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    names = class_names()
    boxes_csv = args.gtsdb / "boxes_gtsrb.csv"
    for f in (args.weights, args.classifier, boxes_csv):
        if not f.exists():
            raise SystemExit(f"{f} not found (see detector/README.md for downloads and data setup).")
    classifiers = {"final (best.pt)": args.classifier}
    if args.classifier_old.exists():
        classifiers["old (best_gtsrb.pt)"] = args.classifier_old
    else:
        print(f"Note: {args.classifier_old} not found; the two-classifier comparison is skipped.")
    clf_names = list(classifiers)

    gt = load_ground_truth(boxes_csv)
    image_dir = args.gtsdb / "images" / "val"
    images = [image_dir / n for n in sorted(gt)]
    n_signs = sum(len(v) for v in gt.values())
    print(f"GTSDB val: {len(images)} images with signs, {n_signs} signs")

    cache = None
    if args.reuse and CACHE.exists():
        cache = json.loads(CACHE.read_text())
        ok = (cache.get("weights") == str(args.weights) and cache.get("low", 1) <= min(args.det_thresholds)
              and set(cache.get("classifiers", {})) == set(classifiers))
        if ok:
            print(f"Reusing {CACHE}")
        else:
            print("Cache does not match these arguments; running again.")
            cache = None
    if cache is None:
        cache = build_cache(args, images, classifiers)
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(cache))

    # ---- sweep
    rows, results = [], {}
    for clf in clf_names:
        for td in args.det_thresholds:
            for tc in args.cls_thresholds:
                r = evaluate_setting(cache, gt, clf, td, tc)
                results[(clf, td, tc)] = r
                rows.append({k: (round(v, 4) if isinstance(v, float) else v)
                             for k, v in r.items() if not k.startswith("_")})
    main_td, main_tc = args.main
    if (clf_names[0], main_td, main_tc) not in results:
        for clf in clf_names:
            results[(clf, main_td, main_tc)] = evaluate_setting(cache, gt, clf, main_td, main_tc)

    print(f"\n{'classifier':<20}{'det':>5}{'cls':>6}{'found':>7}{'correct':>8}{'e2e':>7}"
          f"{'missed':>7}{'reject':>7}{'wrong':>6}{'FA/img':>8}")
    for r in rows:
        print(f"{r['classifier']:<20}{r['det_threshold']:>5.2f}{r['cls_threshold']:>6.2f}{r['found']:>7}"
              f"{r['correct']:>8}{r['end_to_end_rate']:>7.3f}{r['missed_by_detector']:>7}"
              f"{r['rejected_by_classifier']:>7}{r['wrong_class']:>6}{r['false_alarms_per_image']:>8.3f}")

    # ---- per class at the main thresholds (and at every detection threshold with cls 0.50)
    class_rows = []
    for clf in clf_names:
        for td in sorted(set(args.det_thresholds) | {main_td}):
            key = (clf, td, main_tc)
            if key not in results:
                results[key] = evaluate_setting(cache, gt, clf, td, main_tc)
            class_rows += by_class(results[key], names)
    for clf in clf_names:
        print(f"\nBy class, {clf}, det {main_td:.2f} / cls {main_tc:.2f}:")
        for r in class_rows:
            if r["classifier"] == clf and r["det_threshold"] == main_td:
                print(f"  {r['group']:<28} {r['correct']:>3}/{r['signs']:<3} e2e {r['end_to_end_rate']:.3f}  "
                      f"missed {r['missed_by_detector']}, rejected {r['rejected_by_classifier']}, "
                      f"wrong {r['wrong_class']}")

    # ---- unknown signs: false boxes and their classifier confidence
    fb_rows, fb_items = [], []
    for clf in clf_names:
        for td in args.det_thresholds:
            r = results[(clf, td, main_tc)]
            fbs = [o for o in r["_outputs"] if o["gt"] < 0]
            n50 = sum(o["conf"] >= 0.50 for o in fbs)
            fb_rows.append({"classifier": clf, "det_threshold": td, "false_boxes": len(fbs),
                            "conf_ge_0.50": n50, "share_ge_0.50": round(n50 / max(len(fbs), 1), 4),
                            "per_image_ge_0.50": round(n50 / len(gt), 4)})
    low = min(args.det_thresholds)
    fbs = [o for o in results[(clf_names[0], low, main_tc)]["_outputs"] if o["gt"] < 0]
    fb_items = sorted(fbs, key=lambda o: -o["conf"])[:12]
    print(f"\nUnknown signs (false boxes; conf >= 0.50 means run_pipeline would report them):")
    for r in fb_rows:
        print(f"  {r['classifier']:<20} det {r['det_threshold']:.2f}: {r['false_boxes']:>3} false boxes, "
              f"{r['conf_ge_0.50']:>3} with conf >= 0.50 ({r['per_image_ge_0.50']:.3f} per image)")

    # ---- speed
    speed_rows = []
    if not args.no_speed:
        import torch
        set_classifier_weights(args.classifier)
        dev = "GPU (" + torch.cuda.get_device_name(0) + ")" if torch.cuda.is_available() else "CPU"
        import platform
        label = dev if dev != "CPU" else f"CPU ({platform.processor() or platform.machine()}, {os.cpu_count()} threads)"
        print(f"\nSpeed on {label}, {args.speed_images} images...")
        speed_rows.append(measure_speed(images, args.speed_images, label))
        print("  " + ", ".join(f"{k} {v}" for k, v in speed_rows[-1].items()))

    # ---- write
    RESULTS.mkdir(parents=True, exist_ok=True)
    def write(path, data):
        if not data:
            return
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    write(RESULTS / "m2_pipeline_eval.csv", rows)
    write(RESULTS / "m2_pipeline_eval_by_class.csv", class_rows)
    write(RESULTS / "m2_pipeline_eval_falseboxes.csv", fb_rows)
    write(RESULTS / "m2_pipeline_eval_falseboxes_top12.csv",
          [{"rank": i, "image": o["image"], "x": o["box"]["x"], "y": o["box"]["y"], "w": o["box"]["w"],
            "h": o["box"]["h"], "det_score": round(o["box"]["score"], 4), "class_id": o["cls"],
            "class_name": names.get(o["cls"], "?"), "confidence": round(o["conf"], 4),
            "classifier": clf_names[0], "det_threshold": low}
           for i, o in enumerate(fb_items, 1)])
    write(RESULTS / "m2_pipeline_eval_speed.csv", speed_rows)
    draw_main(rows, FIGURES / "m2_pipeline_eval.png", clf_names)
    if fb_items:
        draw_falseboxes(fb_items, image_dir, names, FIGURES / "m2_pipeline_eval_falseboxes.png")
    print(f"\nWrote {RESULTS}/m2_pipeline_eval.csv, _by_class.csv, _falseboxes.csv, _falseboxes_top12.csv, _speed.csv")
    print(f"Wrote {FIGURES}/m2_pipeline_eval.png, m2_pipeline_eval_falseboxes.png")


if __name__ == "__main__":
    main()
