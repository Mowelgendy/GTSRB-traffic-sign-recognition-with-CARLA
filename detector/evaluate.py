"""Detector evaluation: PR curve, recall by size and class, failures, CARLA zero-shot (M2-05).

Run from the repository root (CPU is fine, a few minutes):

    python -m detector.evaluate --weights detector/weights/best.pt
    python -m detector.evaluate --reuse            # redraw from saved predictions, no model run
    python -m detector.evaluate --help

Writes:
    report/results/detector_eval.csv             summary (experiment,train_set,test_set,metric,value,notes)
    report/results/detector_eval_by_class.csv    recall per GTSRB class on GTSDB val
    report/results/detector_eval_failures.csv    the 12 failure cases shown in the figure
    report/results/detector_eval_thresholds.csv  precision/recall/F1 at thresholds 0.05..0.50
    report/figures/m2_eval_pr_curve.png          PR curve + confusion counts at the threshold
    report/figures/m2_eval_recall_size_class.png recall by box size and by sign class
    report/figures/m2_eval_failures.png          6 missed signs + 6 false boxes
    detector/runs/eval/<weights>_gtsdb_val_preds.json   raw predictions (git-ignored)

Assumptions (also in detector/README.md):
1. Test set: GTSDB val (300 images, 361 signs). Ground truth and classes come from
   data/gtsdb_yolo/boxes_gtsrb.csv, whose val class ids are already corrected
   (prepare_gtsdb.py, assumption 7). Class -1 (one broken label) counts in the totals only.
2. Matching: predictions sorted by score; each takes the unmatched ground-truth box with the
   highest IoU, if IoU >= 0.5 (VOC/COCO style). A prediction that matches nothing is a
   false box; a ground-truth box that nobody matches is a missed sign.
3. The PR curve uses all predictions with score >= 0.001; the operating point is the
   detection threshold 0.40 from common/interface.py. AP50 uses 101-point interpolation
   (as COCO and ultralytics), so it should be close to ultralytics' mAP50.
4. Box size = sqrt(w * h) of the ground-truth box: small < 32 px, medium 32-64, large > 64.
5. Failures: 6 missed signs drawn at random (seed 42) and the 6 false boxes with the
   highest scores (if fewer than 6 pass the threshold, the next ones below it are shown
   and marked "below thr."). "best score" of a missed sign = the highest score of any prediction
   with IoU >= 0.5 on it, even below the threshold (0 = never found).
6. CARLA zero-shot: ultralytics val of the same weights on data/carla train and val
   splits (the test split is not touched). Recorded next to the reference numbers in
   the issue, which were measured earlier (likely with the 960 baseline).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
from pathlib import Path

import numpy as np

from common.interface import DETECTION_THRESHOLD

SEED = 42
IOU_MATCH = 0.5
SMALL, LARGE = 32, 64
SPEED_LIMITS = [0, 1, 2, 3, 4, 5, 7, 8]
THRESHOLD_SWEEP = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]
RESULTS = Path("report/results")
FIGURES = Path("report/figures")
CLASS_MAP = Path("common/class_map.csv")
ISSUE_CARLA_REFERENCE = {  # from issue M2-05, measured before this script
    "carla_train": {"mAP50": 0.862, "recall": 0.823},
    "carla_val": {"mAP50": 0.798, "recall": 0.716},
}


# ---------------------------------------------------------------- data

def class_names() -> dict[int, str]:
    names = {-1: "unknown (broken label)"}
    with open(CLASS_MAP, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            names[int(row["gtsrb_id"])] = row["name"]
    return names


def load_ground_truth(boxes_csv: Path) -> dict[str, list[dict]]:
    """image name -> list of {cls, box (x0, y0, x1, y1)} for the val split."""
    gt: dict[str, list[dict]] = {}
    with open(boxes_csv, newline="") as f:
        for r in csv.DictReader(f):
            if r["split"] != "val":
                continue
            x, y, w, h = (float(r[k]) for k in ("x", "y", "w", "h"))
            gt.setdefault(r["image"], []).append(
                {"cls": int(r["gtsrb_class_id"]), "box": (x, y, x + w, y + h)})
    return gt


def predict_all(weights: Path, images: list[Path], imgsz: int) -> dict[str, list[list[float]]]:
    """image name -> [[x0, y0, x1, y1, score], ...] with score >= 0.001."""
    import torch
    from ultralytics import YOLO

    model = YOLO(str(weights))
    device = 0 if torch.cuda.is_available() else "cpu"
    preds = {}
    for i, img in enumerate(images, 1):
        r = model.predict(str(img), imgsz=imgsz, conf=0.001, max_det=300,
                          device=device, verbose=False)[0]
        xyxy = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else np.zeros((0, 4))
        conf = r.boxes.conf.cpu().numpy() if r.boxes is not None else np.zeros(0)
        preds[img.name] = [[*map(float, b), float(c)] for b, c in zip(xyxy, conf)]
        if i % 50 == 0 or i == len(images):
            print(f"  predicted {i}/{len(images)} images", flush=True)
    return preds


def weights_imgsz(weights: Path, default: int = 960) -> int:
    """The image size the weights were trained at (as detector/infer.py does)."""
    try:
        from ultralytics import YOLO
        args = (getattr(YOLO(str(weights)), "ckpt", None) or {}).get("train_args", {}) or {}
        return int(args.get("imgsz", default))
    except Exception:
        return default


# ---------------------------------------------------------------- matching

def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(gt: dict, preds: dict) -> tuple[list[dict], list[dict]]:
    """Greedy matching per image. Returns (prediction records, ground-truth records)."""
    pred_recs, gt_recs = [], []
    for name in sorted(set(gt) | set(preds)):
        g = gt.get(name, [])
        p = sorted(preds.get(name, []), key=lambda q: -q[4])
        taken = [False] * len(g)
        best_score = [0.0] * len(g)
        for q in p:
            ious = [iou(q[:4], gi["box"]) for gi in g]
            for j, v in enumerate(ious):
                if v >= IOU_MATCH:
                    best_score[j] = max(best_score[j], q[4])
            cand = [(v, j) for j, v in enumerate(ious) if v >= IOU_MATCH and not taken[j]]
            if cand:
                _, j = max(cand)
                taken[j] = True
                pred_recs.append({"image": name, "box": q[:4], "score": q[4], "tp": True,
                                  "gt_index": j, "max_iou": max(ious)})
            else:
                pred_recs.append({"image": name, "box": q[:4], "score": q[4], "tp": False,
                                  "gt_index": -1, "max_iou": max(ious) if ious else 0.0})
        for j, gi in enumerate(g):
            x0, y0, x1, y1 = gi["box"]
            gt_recs.append({"image": name, "box": gi["box"], "cls": gi["cls"],
                            "size": float(np.sqrt((x1 - x0) * (y1 - y0))),
                            "best_score": best_score[j], "index": j})
    # a ground-truth box is "found at threshold t" if a TP prediction with score >= t matched it
    found = {(r["image"], r["gt_index"]): r["score"] for r in pred_recs if r["tp"]}
    for g_ in gt_recs:
        g_["matched_score"] = found.get((g_["image"], g_["index"]), 0.0)
    return pred_recs, gt_recs


def pr_curve(pred_recs: list[dict], n_gt: int):
    order = sorted(pred_recs, key=lambda r: -r["score"])
    tp = np.cumsum([r["tp"] for r in order])
    fp = np.cumsum([not r["tp"] for r in order])
    scores = np.array([r["score"] for r in order])
    recall = tp / max(n_gt, 1)
    precision = tp / np.maximum(tp + fp, 1)
    # 101-point interpolated AP (precision envelope)
    env = np.maximum.accumulate(precision[::-1])[::-1] if len(precision) else precision
    ap = 0.0
    for t in np.linspace(0, 1, 101):
        ok = recall >= t
        ap += env[ok].max() if ok.any() else 0.0
    return precision, recall, scores, ap / 101


# ---------------------------------------------------------------- figures

def draw_pr(precision, recall, scores, ap, op: dict, out: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax, axc) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.5, 1]})
    ax.plot(recall, precision, color="#4C78A8", lw=2, label=f"PR curve (AP50 = {ap:.3f})")
    ax.scatter([op["recall"]], [op["precision"]], color="#E45756", s=70, zorder=5,
               label=f"threshold {op['threshold']:.2f}: P={op['precision']:.3f}, R={op['recall']:.3f}")
    for t in (0.05, 0.1, 0.15, 0.25, 0.6, 0.8):
        k = np.searchsorted(-scores, -t)
        if 0 < k <= len(recall):
            ax.annotate(f"{t:.2f}", (recall[k - 1], precision[k - 1]), fontsize=7,
                        textcoords="offset points", xytext=(-14, -12), color="gray")
            ax.plot(recall[k - 1], precision[k - 1], ".", color="gray")
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=8)

    m = np.array([[op["tp"], op["fn"]], [op["fp"], 0]])
    axc.imshow([[1, 0.35], [0.35, 0]], cmap="Blues", vmin=0, vmax=1.2)
    labels = [[f"found\nTP = {op['tp']}", f"missed\nFN = {op['fn']}"],
              [f"false box\nFP = {op['fp']}", "background\n(not counted)"]]
    for i in range(2):
        for j in range(2):
            axc.text(j, i, labels[i][j], ha="center", va="center", fontsize=11,
                     color="white" if (i, j) == (0, 0) else "black")
    axc.set_xticks([0, 1], ["detected", "not detected"])
    axc.set_yticks([0, 1], ["real sign", "no sign"])
    axc.set_title(f"confusion at threshold {op['threshold']:.2f} (IoU >= {IOU_MATCH})", fontsize=10)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)


def draw_size_class(size_rows: list[dict], class_rows: list[dict], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1, 2.4]})
    xs = [r["group"] for r in size_rows]
    ys = [r["recall"] for r in size_rows]
    bars = a1.bar(xs, ys, color=["#E45756", "#F58518", "#54A24B"])
    for b, r in zip(bars, size_rows):
        a1.text(b.get_x() + b.get_width() / 2, r["recall"] + 0.01,
                f"{r['recall']:.2f}\n({r['found']}/{r['n']})", ha="center", fontsize=9)
    a1.set_ylim(0, 1.15)
    a1.set_ylabel(f"recall at threshold {DETECTION_THRESHOLD}")
    a1.set_title("by box size, sqrt(w*h)", fontsize=10)
    a1.grid(axis="y", alpha=0.3)

    xs = [r["group"] for r in class_rows]
    ys = [r["recall"] for r in class_rows]
    colors = ["#B279A2" if r["group"] in ("Yield", "Stop") else
              "#4C78A8" if r["group"].startswith("Speed") else "#9D9D9D" for r in class_rows]
    bars = a2.bar(range(len(xs)), ys, color=colors)
    for b, r in zip(bars, class_rows):
        a2.text(b.get_x() + b.get_width() / 2, r["recall"] + 0.01, f"{r['found']}/{r['n']}",
                ha="center", fontsize=8)
    a2.set_xticks(range(len(xs)), xs, rotation=30, ha="right", fontsize=8)
    a2.set_ylim(0, 1.12)
    a2.set_title("by sign class (corrected GTSRB ids)", fontsize=10)
    a2.grid(axis="y", alpha=0.3)
    fig.suptitle("GTSDB val: recall of the final detector", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def draw_failures(failures: list[dict], image_dir: Path, out: Path) -> None:
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 6, figsize=(18, 6.6))
    for ax, f in zip(axes.ravel(), failures):
        bgr = cv2.imdecode(np.fromfile(str(image_dir / f["image"]), np.uint8), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        x0, y0, x1, y1 = f["box"]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        half = max(48, 2.5 * max(x1 - x0, y1 - y0))
        X0, Y0 = int(max(0, cx - half)), int(max(0, cy - half))
        X1, Y1 = int(min(w, cx + half)), int(min(h, cy + half))
        crop = rgb[Y0:Y1, X0:X1].copy()
        color = (255, 200, 0) if f["kind"] == "missed" else (255, 0, 0)
        cv2.rectangle(crop, (int(x0 - X0), int(y0 - Y0)), (int(x1 - X0), int(y1 - Y0)), color, 2)
        ax.imshow(crop)
        ax.set_title(f"{f['id']} {f['kind']}: {f['image']}\n{f['detail']}", fontsize=8)
        ax.axis("off")
    fig.suptitle("Top: 6 missed signs (yellow, random, seed 42).  "
                 "Bottom: the 6 most confident false boxes (red).", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- CARLA

def carla_zero_shot(weights: Path, yaml: Path, imgsz: int) -> dict[str, dict]:
    import torch
    from ultralytics import YOLO

    device = 0 if torch.cuda.is_available() else "cpu"
    out = {}
    for split in ("train", "val"):
        m = YOLO(str(weights)).val(data=str(yaml), split=split, imgsz=imgsz, batch=8,
                                   device=device, plots=False, verbose=False,
                                   project=str(Path("detector/runs/eval").resolve()),
                                   name=f"carla_{split}", exist_ok=True)
        out[f"carla_{split}"] = {"precision": float(m.box.mp), "recall": float(m.box.mr),
                                 "mAP50": float(m.box.map50), "mAP50-95": float(m.box.map)}
        r = out[f"carla_{split}"]
        print(f"  CARLA {split}: P={r['precision']:.3f} R={r['recall']:.3f} "
              f"mAP50={r['mAP50']:.3f} mAP50-95={r['mAP50-95']:.3f}")
    return out


# ---------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> None:
    data_root = Path(os.environ.get("DATA_ROOT", "./data"))
    p = argparse.ArgumentParser(
        description="Evaluate the sign detector on GTSDB val (PR curve, recall by size and "
                    "class, failure cases) and zero-shot on the CARLA sample. Run from the repo root.")
    p.add_argument("--weights", type=Path, default=Path("detector/weights/best.pt"))
    p.add_argument("--imgsz", type=int, default=None, help="default: the size the weights were trained at")
    p.add_argument("--threshold", type=float, default=DETECTION_THRESHOLD,
                   help=f"operating point (default: DETECTION_THRESHOLD = {DETECTION_THRESHOLD})")
    p.add_argument("--gtsdb", type=Path, default=data_root / "gtsdb_yolo")
    p.add_argument("--carla-yaml", type=Path, default=data_root / "carla" / "data_carla.yaml")
    p.add_argument("--no-carla", action="store_true", help="skip the CARLA zero-shot part")
    p.add_argument("--reuse", action="store_true",
                   help="reuse saved GTSDB predictions instead of running the model again")
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args(argv)

    if not args.weights.exists():
        raise SystemExit(f"{args.weights} not found (download it, link in detector/README.md).")
    boxes_csv = args.gtsdb / "boxes_gtsrb.csv"
    if not boxes_csv.exists():
        raise SystemExit(f"{boxes_csv} not found. Run python -m detector.prepare_gtsdb first.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    imgsz = args.imgsz or weights_imgsz(args.weights)
    tag = args.weights.stem
    names = class_names()
    image_dir = args.gtsdb / "images" / "val"
    print(f"Weights {args.weights} at imgsz {imgsz}; threshold {args.threshold}")

    # 1. predictions on GTSDB val
    pred_file = Path("detector/runs/eval") / f"{tag}_gtsdb_val_preds.json"
    if args.reuse and pred_file.exists():
        preds = json.loads(pred_file.read_text())
        print(f"Reusing {pred_file}")
    else:
        images = sorted(q for q in image_dir.iterdir() if q.suffix.lower() in {".jpg", ".png"})
        print(f"Predicting {len(images)} GTSDB val images (score >= 0.001)...")
        preds = predict_all(args.weights, images, imgsz)
        pred_file.parent.mkdir(parents=True, exist_ok=True)
        pred_file.write_text(json.dumps({"imgsz": imgsz, "weights": str(args.weights), **preds}))
    preds = {k: v for k, v in preds.items() if k not in ("imgsz", "weights")}

    gt = load_ground_truth(boxes_csv)
    pred_recs, gt_recs = match(gt, preds)
    n_gt = len(gt_recs)
    precision, recall, scores, ap = pr_curve(pred_recs, n_gt)

    t = args.threshold
    tp = sum(r["tp"] and r["score"] >= t for r in pred_recs)
    fp = sum((not r["tp"]) and r["score"] >= t for r in pred_recs)
    fn = n_gt - tp
    op = {"threshold": t, "tp": tp, "fp": fp, "fn": fn,
          "precision": tp / max(tp + fp, 1), "recall": tp / max(n_gt, 1)}
    op["f1"] = 2 * op["precision"] * op["recall"] / max(op["precision"] + op["recall"], 1e-9)
    print(f"\nGTSDB val: {n_gt} signs, AP50 = {ap:.3f}")
    print(f"At threshold {t}: TP {tp}, FP {fp}, FN {fn} -> precision {op['precision']:.3f}, "
          f"recall {op['recall']:.3f}, F1 {op['f1']:.3f}")

    sweep = []
    for th in THRESHOLD_SWEEP:
        a = sum(r["tp"] and r["score"] >= th for r in pred_recs)
        b = sum((not r["tp"]) and r["score"] >= th for r in pred_recs)
        pp, rr = a / max(a + b, 1), a / max(n_gt, 1)
        sweep.append({"threshold": th, "tp": a, "fp": b, "fn": n_gt - a, "precision": round(pp, 4),
                      "recall": round(rr, 4), "f1": round(2 * pp * rr / max(pp + rr, 1e-9), 4)})
    print("\nThreshold sweep (detector only):")
    for r in sweep:
        mark = "  <- current DETECTION_THRESHOLD" if abs(r["threshold"] - t) < 1e-9 else ""
        print(f"  {r['threshold']:.2f}: TP {r['tp']:>3} FP {r['fp']:>3} FN {r['fn']:>3}  "
              f"P {r['precision']:.3f} R {r['recall']:.3f} F1 {r['f1']:.3f}{mark}")

    # 2. recall by size
    found = lambda g: g["matched_score"] >= t
    size_rows = []
    for group, lo, hi in ((f"small (<{SMALL} px)", 0, SMALL), (f"medium ({SMALL}-{LARGE} px)", SMALL, LARGE),
                          (f"large (>{LARGE} px)", LARGE, 1e9)):
        sel = [g for g in gt_recs if lo <= g["size"] < hi]
        k = sum(found(g) for g in sel)
        size_rows.append({"group": group, "n": len(sel), "found": k, "recall": k / max(len(sel), 1)})

    # 3. recall by class
    per_class = []
    for c in sorted({g["cls"] for g in gt_recs}):
        sel = [g for g in gt_recs if g["cls"] == c]
        k = sum(found(g) for g in sel)
        per_class.append({"gtsrb_id": c, "name": names.get(c, "?"), "n": len(sel), "found": k,
                          "recall": round(k / len(sel), 4)})
    def group_row(label, ids):
        sel = [g for g in gt_recs if g["cls"] in ids]
        k = sum(found(g) for g in sel)
        return {"group": label, "n": len(sel), "found": k, "recall": k / max(len(sel), 1)}
    class_rows = [group_row("Yield", [13]), group_row("Stop", [14])]
    class_rows += [group_row(names[c], [c]) for c in SPEED_LIMITS]
    class_rows.append(group_row("all speed limits", SPEED_LIMITS))
    others = [c for c in names if c >= 0 and c not in SPEED_LIMITS + [13, 14]]
    class_rows.append(group_row("all other classes", others))
    class_rows = [r for r in class_rows if r["n"] > 0]

    print("\nRecall by size:")
    for r in size_rows:
        print(f"  {r['group']:<20} {r['found']:>3}/{r['n']:<3}  {r['recall']:.3f}")
    print("Recall by class:")
    for r in class_rows:
        print(f"  {r['group']:<28} {r['found']:>3}/{r['n']:<3}  {r['recall']:.3f}")

    # 4. failures
    rng = random.Random(args.seed)
    missed = [g for g in gt_recs if not found(g)]
    missed_pick = rng.sample(missed, min(6, len(missed)))
    # the 6 most confident false boxes; if fewer than 6 pass the threshold, the next ones
    # below it are shown too and marked as such
    false_boxes = sorted([r for r in pred_recs if not r["tp"]], key=lambda r: -r["score"])[:6]
    failures = []
    for i, g in enumerate(missed_pick, 1):
        failures.append({"id": f"M{i}", "kind": "missed", "image": g["image"], "box": g["box"],
                         "detail": f"{names.get(g['cls'], '?')[:28]}, {g['size']:.0f} px, "
                                   f"best score {g['best_score']:.2f}",
                         "class": g["cls"], "size": round(g["size"], 1),
                         "score": round(g["best_score"], 3), "iou": ""})
    for i, r in enumerate(false_boxes, 1):
        x0, y0, x1, y1 = r["box"]
        failures.append({"id": f"F{i}", "kind": "false box", "image": r["image"], "box": r["box"],
                         "detail": f"score {r['score']:.2f}{'' if r['score'] >= t else ' (below thr.)'}, "
                                   f"{np.sqrt((x1-x0)*(y1-y0)):.0f} px, IoU w/ sign {r['max_iou']:.2f}",
                         "class": "", "size": round(float(np.sqrt((x1 - x0) * (y1 - y0))), 1),
                         "score": round(r["score"], 3), "iou": round(r["max_iou"], 3)})
    print(f"\nMissed signs at {t}: {len(missed)} "
          f"({sum(g['best_score'] > 0 for g in missed)} found below the threshold, "
          f"{sum(g['best_score'] == 0 for g in missed)} never found)")
    print("Failure cases:")
    for f in failures:
        print(f"  {f['id']:<3} {f['kind']:<9} {f['image']}  {f['detail']}")

    # 5. CARLA zero-shot
    carla = {}
    if not args.no_carla and args.carla_yaml.exists():
        print("\nCARLA zero-shot (train and val splits)...")
        carla = carla_zero_shot(args.weights, args.carla_yaml, imgsz)
    elif not args.no_carla:
        print(f"\nNo CARLA data at {args.carla_yaml}; skipping the zero-shot part.")

    # ---- write results
    RESULTS.mkdir(parents=True, exist_ok=True)
    exp = f"m2-05_eval_{tag}"
    note = f"weights {args.weights.as_posix()}, imgsz {imgsz}, IoU {IOU_MATCH}, threshold {t}"
    rows = [[exp, "gtsdb_train", "gtsdb_val", "AP50_own", round(ap, 4), note + "; 101-point AP"]]
    for k in ("precision", "recall", "f1", "tp", "fp", "fn"):
        rows.append([exp, "gtsdb_train", "gtsdb_val", f"{k}@{t}", round(op[k], 4), note])
    for r in size_rows:
        rows.append([exp, "gtsdb_train", "gtsdb_val", f"recall@{t} {r['group']}", round(r["recall"], 4),
                     f"{r['found']}/{r['n']} signs; size = sqrt(w*h)"])
    for r in class_rows:
        rows.append([exp, "gtsdb_train", "gtsdb_val", f"recall@{t} {r['group']}", round(r["recall"], 4),
                     f"{r['found']}/{r['n']} signs; corrected GTSRB ids"])
    for split, ref in ISSUE_CARLA_REFERENCE.items():
        for k, v in ref.items():
            rows.append(["m2-05_carla_reference", "gtsdb_train", split, k, v,
                         "zero-shot reference numbers given in issue M2-05 (measured earlier)"])
    for split, met in carla.items():
        for k, v in met.items():
            rows.append([exp, "gtsdb_train", split, k, round(v, 4),
                         f"zero-shot (no CARLA training); weights {args.weights.as_posix()}, imgsz {imgsz}"])
    with open(RESULTS / "detector_eval.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "train_set", "test_set", "metric", "value", "notes"])
        w.writerows(rows)
    with open(RESULTS / "detector_eval_thresholds.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["threshold", "tp", "fp", "fn", "precision", "recall", "f1"])
        w.writeheader()
        w.writerows(sweep)
    with open(RESULTS / "detector_eval_by_class.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["gtsrb_id", "name", "n", "found", "recall"])
        w.writeheader()
        w.writerows(per_class)
    with open(RESULTS / "detector_eval_failures.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "kind", "image", "x0", "y0", "x1", "y1", "gtsrb_class", "size_px",
                    "score", "max_iou", "detail"])
        for x in failures:
            w.writerow([x["id"], x["kind"], x["image"], *[round(v) for v in x["box"]],
                        x["class"], x["size"], x["score"], x["iou"], x["detail"]])

    draw_pr(precision, recall, scores, ap, op, FIGURES / "m2_eval_pr_curve.png",
            f"GTSDB val, {tag} at {imgsz} px ({n_gt} signs)")
    draw_size_class(size_rows, class_rows, FIGURES / "m2_eval_recall_size_class.png")
    draw_failures(failures, image_dir, FIGURES / "m2_eval_failures.png")
    print(f"\nWrote {RESULTS}/detector_eval.csv, detector_eval_by_class.csv, detector_eval_failures.csv, "
          "detector_eval_thresholds.csv")
    print(f"Wrote {FIGURES}/m2_eval_pr_curve.png, m2_eval_recall_size_class.png, m2_eval_failures.png")


if __name__ == "__main__":
    main()
