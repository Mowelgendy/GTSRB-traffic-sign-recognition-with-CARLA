"""CARLA experiments with the real models: sim-to-real results (issue M3-07).

No CARLA server needed: runs on the saved frames of data/carla_full. Run from the repository root,
in this order:

    python -m carla_sim.dataset_report            # once, makes data/carla_full/boxes.csv
    python -m carla_sim.experiments sweep         # val: threshold sweep, choice of thresholds
    python -m carla_sim.experiments test          # test: once per model, at the chosen thresholds
    python -m carla_sim.experiments speed         # ms per stage on the GPU and on the CPU
    python -m carla_sim.experiments false-alarms  # which classes the false alarms were given (no new run)

Models (the detector is the same in both, best_n1280.pt, it has never seen CARLA):
    before    classifier/weights/best_gtsrb.pt   GTSRB only
    carla_ft  classifier/weights/best.pt         best_carla.pt, fine-tuned on CARLA train crops

Fairness rules (agreed with Member 1):
- Thresholds are chosen on val ONLY, from the "before" rows: neither the detector nor the GTSRB-only
  classifier has seen CARLA. carla_ft used the val crops to choose its epoch, so its val rows are
  optimistic and shown for information only; they never choose anything.
- Choice: the highest end-to-end rate; within 0.005 of it, the fewest false alarms per image; then
  the higher detection threshold.
- Test is run once per model, at the chosen thresholds. Every test run is written to
  report/results/sim_to_real_test_runs.csv, and a second run of the same setup is refused
  (--force overrides it, and the log keeps both).
- Class 2 (speed limit 50) on test is "indicative, not fully blind": Member 1 compared four candidate
  classifiers on the Town15 crops, and the synthetic plates were added after class 2 failed there.

Method: the same as detector/pipeline_eval.py (Member 2, GTSDB), so the numbers compare.
1. The detector runs once per frame at score >= 0.001; a detection threshold t keeps boxes >= t.
2. Boxes with score >= the lowest t are cut with crop_with_margin and classified once per classifier.
3. Kept boxes, highest score first, each take the unmatched label box with the highest IoU >= 0.5.
Counting rules from M3-05 (carla_sim/README.md):
- signs = label boxes with a GTSRB class (1, 2, 3, 13, 14). found = matched by a kept box.
  correct = found, confidence >= c and right class. A sign is lost in exactly one place: missed by
  the detector, rejected by the classifier (confidence < c) or wrong class.
- detector recall = found / signs; classifier accuracy on found boxes = correct / found;
  end-to-end rate = correct / signs.
- "not in GTSRB" label boxes (40, 90, untyped) count for the detector recall of their own group only.
- False alarm = a pipeline output (score >= t, confidence >= c) that is not a correct detection:
  background (on no label box), wrong class on a GTSRB sign, or any class on a sign that is not in
  GTSRB. False alarms per image = their number / all frames of the split (also frames without signs).
  Signs narrower than 16 px and backs of signs have no label, so some "background" alarms are real
  signs: the false-alarm numbers are an upper bound.

Outputs:
    report/results/sim_to_real.csv              main results: models, split, by weather, distance, class
    report/results/sim_to_real_sweep_val.csv    every threshold pair on val, both models
    report/results/sim_to_real_choice.csv       the chosen thresholds and the rule
    report/results/sim_to_real_gtsdb.csv        short sim-to-real table: GTSDB against CARLA
    report/results/sim_to_real_test_runs.csv    every test run that was made
    report/results/m3_failures_<models>.csv     the 12 worst test frames and their failures
    report/results/m3_speed.csv                 ms per stage, GPU and CPU
    report/results/sim_to_real_false_alarm_classes.csv  class given to every background false alarm
    report/figures/m3_failures_<models>.png     the 12 worst test frames
Every result file has the md5 of the weights. Cache (not committed): data/carla_full/experiments_cache/.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from carla_sim.collect import DEFAULT_OUT, read_csv
from common.utils import crop_with_margin
from detector.pipeline_eval import iou, read_rgb, to_box

REPO_ROOT = Path(__file__).resolve().parent.parent
DETECTOR_WEIGHTS = REPO_ROOT / "detector" / "weights" / "best.pt"
MODELS = {"before": REPO_ROOT / "classifier" / "weights" / "best_gtsrb.pt",
          "carla_ft": REPO_ROOT / "classifier" / "weights" / "best.pt"}
DET_THRESHOLDS = [0.10, 0.15, 0.25, 0.40]
CLS_THRESHOLDS = [0.35, 0.50, 0.65]
CHOOSE_WITH = "before"
TIE = 0.005
IOU_MATCH = 0.5
GPU_BUDGET_MS = 25.0
WEATHERS = ["clear", "cloudy", "rain", "dusk", "night"]
DISTANCES = ["5-10 m", "10-20 m", "20-30 m", "over 30 m", "under 5 m"]
NOT_IN_GTSRB = "not in GTSRB (40, 90 or untyped)"
GTSDB_NAMES = {"before": "old (best_gtsrb.pt)", "carla_ft": "final (best.pt)"}
RESULT_COLUMNS = ["models", "split", "det_threshold", "cls_threshold", "group_type", "group", "frames", "signs",
                  "found", "correct", "missed_by_detector", "rejected_by_classifier", "wrong_class",
                  "detector_recall", "classifier_accuracy_on_found", "end_to_end_rate", "false_alarms_background",
                  "false_alarms_wrong_class", "false_alarms_not_in_gtsrb", "false_alarms_per_image", "note",
                  "detector_md5", "classifier_md5"]


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["sweep", "test", "speed", "speed-one", "false-alarms"],
                    help="sweep: val; test: test once per model; speed: ms per stage on GPU and CPU")
    ap.add_argument("--data", type=Path, default=DEFAULT_OUT.parent / "carla_full",
                    help="dataset folder (default: data/carla_full)")
    ap.add_argument("--results", type=Path, default=REPO_ROOT / "report" / "results", help="results folder")
    ap.add_argument("--figures", type=Path, default=REPO_ROOT / "report" / "figures", help="figures folder")
    ap.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS),
                    help="classifiers to run (default: both)")
    ap.add_argument("--det-thresholds", type=float, nargs="+", default=DET_THRESHOLDS,
                    help="detection thresholds of the sweep (default: 0.10 0.15 0.25 0.40)")
    ap.add_argument("--cls-thresholds", type=float, nargs="+", default=CLS_THRESHOLDS,
                    help="classification thresholds of the sweep (default: 0.35 0.50 0.65)")
    ap.add_argument("--force", action="store_true", help="test: run again even if this setup was already tested")
    ap.add_argument("--dummy", action="store_true", help="use common/dummies.py instead of the real models")
    ap.add_argument("--limit", type=int, default=None, help="only the first N frames of the split (for tests)")
    ap.add_argument("--speed-frames", type=int, default=30, help="frames for the speed measurement (default: 30)")
    ap.add_argument("--cpu", action="store_true", help=argparse.SUPPRESS)
    return ap.parse_args(argv)


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------- data
def load_split(data: Path, split: str, limit: int | None):
    """Returns (frames, label boxes per image). Boxes come from boxes.csv (dataset_report.py)."""
    if not (data / "boxes.csv").exists():
        sys.exit(f"{data / 'boxes.csv'} is missing. Run first: python -m carla_sim.dataset_report")
    frames = [f for f in read_csv(data / "frames.csv") if f["split"] == split]
    if limit:
        frames = frames[:limit]
    keep = {f["image"] for f in frames}
    gt = defaultdict(list)
    for b in read_csv(data / "boxes.csv"):
        if b["image"] in keep:
            x, y, w, h = (int(b[k]) for k in ("box_x", "box_y", "box_w", "box_h"))
            gt[b["image"]].append({"cls": int(b["class_id"]) if b["in_gtsrb"] == "1" else -1, "group": b["group"],
                                   "shape": b["shape"], "distance_bin": b["distance_bin"],
                                   "box": (x, y, x + w, y + h)})
    return frames, gt


# ---------------------------------------------------------------- models and cache
def model_ids(args) -> tuple[str, dict[str, str]]:
    if args.dummy:
        return "dummy", {m: "dummy" for m in args.models}
    missing = [p for p in [DETECTOR_WEIGHTS] + [MODELS[m] for m in args.models] if not p.exists()]
    if missing:
        sys.exit("Missing weights (see the M3-07 issue for the Drive files):\n  " + "\n  ".join(map(str, missing)))
    return md5(DETECTOR_WEIGHTS), {m: md5(MODELS[m]) for m in args.models}


def detect_all(args, data: Path, frames: list[dict], low: float) -> list[list[dict]]:
    """Boxes per frame at score >= 0.001, sorted by score; 'crop' is the index of its crop or -1."""
    if args.dummy:
        from common import dummies
    else:
        import torch
        from ultralytics import YOLO
        from detector.infer import DEFAULT_IMGSZ

        yolo = YOLO(str(DETECTOR_WEIGHTS))
        imgsz = int(((getattr(yolo, "ckpt", None) or {}).get("train_args", {}) or {}).get("imgsz", DEFAULT_IMGSZ))
        device = 0 if torch.cuda.is_available() else "cpu"
        print(f"Detector {DETECTOR_WEIGHTS.name} at imgsz {imgsz} on {device}", flush=True)
    boxes, crops = [], []
    for i, frame in enumerate(frames, 1):
        rgb = read_rgb(data / frame["image"])
        h, w = rgb.shape[:2]
        if args.dummy:
            found = [(b.x, b.y, b.x + b.w, b.y + b.h, b.score) for b in dummies.detect(rgb)]
        else:
            r = yolo.predict(np.ascontiguousarray(rgb[:, :, ::-1]), imgsz=imgsz, conf=0.001, max_det=300,
                             device=device, verbose=False)[0]
            xyxy = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else np.zeros((0, 4))
            conf = r.boxes.conf.cpu().numpy() if r.boxes is not None else np.zeros(0)
            found = [(*q, s) for q, s in zip(xyxy.tolist(), conf.tolist())]
        frame_boxes = []
        for x0, y0, x1, y1, s in sorted(found, key=lambda q: -q[4]):
            b = to_box(x0, y0, x1, y1, s, w, h)
            if b is None:
                continue
            rec = {"x": b.x, "y": b.y, "w": b.w, "h": b.h, "score": b.score, "crop": -1}
            if s >= low:
                crop = crop_with_margin(rgb, b)
                if crop.size:
                    rec["crop"] = len(crops)
                    crops.append(crop)
            frame_boxes.append(rec)
        boxes.append(frame_boxes)
        if i % 100 == 0 or i == len(frames):
            print(f"  detected {i}/{len(frames)} frames", flush=True)
    return boxes, crops


def classify_all(args, model: str, crops: list) -> list[list]:
    if args.dummy:
        from common import dummies
        return [list(dummies.classify(c)) for c in crops]
    from classifier import infer
    infer.WEIGHTS_PATH, infer._model = MODELS[model], None  # as detector/pipeline_eval.py
    print(f"Classifying {len(crops)} crops with {model} ({MODELS[model].name})", flush=True)
    return [[int(c), float(p)] for c, p in infer.classify_batch(crops)] if crops else []


def cached_run(args, split: str, frames: list[dict], det_md5: str, cls_md5: dict) -> dict:
    """Detections and classifier outputs, cached per split, frames and weights."""
    low = min(args.det_thresholds + [min(DET_THRESHOLDS)])
    folder = args.data / "experiments_cache"
    key = f"{split}_{len(frames)}_{det_md5[:8]}_{low}"
    path = folder / f"{key}.json"
    cache = json.loads(path.read_text()) if path.exists() else {}
    if cache.get("detector_md5") != det_md5 or len(cache.get("boxes", [])) != len(frames):
        boxes, crops = detect_all(args, args.data, frames, low)
        cache = {"detector_md5": det_md5, "low": low, "boxes": boxes, "cls": {}}
    else:
        crops = None
    for model, digest in cls_md5.items():
        if cache["cls"].get(model, {}).get("md5") != digest:
            if crops is None:
                _, crops = detect_all(args, args.data, frames, low)
            cache["cls"][model] = {"md5": digest, "out": classify_all(args, model, crops)}
    if not args.dummy:
        folder.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cache))
    return cache


# ---------------------------------------------------------------- evaluation (method of detector/pipeline_eval.py)
def evaluate(frames, gt, cache, model: str, t_det: float, t_cls: float) -> tuple[list[dict], list[dict]]:
    """Returns (one record per label box, one record per pipeline output)."""
    out = cache["cls"][model]["out"]
    signs, outputs = [], []
    for frame, frame_boxes in zip(frames, cache["boxes"]):
        g = gt.get(frame["image"], [])
        taken = [False] * len(g)
        matched = {}
        for b in frame_boxes:
            if b["score"] < t_det:
                break  # sorted by score
            bb = (b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"])
            cand = [(iou(bb, gi["box"]), j) for j, gi in enumerate(g) if not taken[j]]
            cand = [c for c in cand if c[0] >= IOU_MATCH]
            cls, conf = out[b["crop"]] if b["crop"] >= 0 else (-1, 0.0)
            j = max(cand)[1] if cand else -1
            if j >= 0:
                taken[j] = True
                matched[j] = (cls, conf)
            if conf >= t_cls:
                kind = ("background" if j < 0 else "not in GTSRB" if g[j]["cls"] < 0
                        else "correct" if cls == g[j]["cls"] else "wrong class")
                outputs.append({"image": frame["image"], "weather": frame["weather"], "box": bb, "cls": cls,
                                "conf": conf, "score": b["score"], "kind": kind, "gt": j})
        for j, gi in enumerate(g):
            cls, conf = matched.get(j, (None, None))
            where = ("missed by detector" if j not in matched else "rejected by classifier" if conf < t_cls
                     else "correct" if cls == gi["cls"] else "wrong class")
            signs.append({**gi, "image": frame["image"], "weather": frame["weather"], "found": j in matched,
                          "where": where, "pred_cls": cls, "conf": conf})
    return signs, outputs


def summary(signs: list[dict], outputs: list[dict], n_frames: int) -> dict:
    scored = [s for s in signs if s["cls"] >= 0]
    k = lambda w: sum(s["where"] == w for s in scored)
    found = sum(s["found"] for s in scored)
    fa = Counter(o["kind"] for o in outputs)
    alarms = fa["background"] + fa["wrong class"] + fa["not in GTSRB"]
    return {"frames": n_frames, "signs": len(scored), "found": found, "correct": k("correct"),
            "missed_by_detector": k("missed by detector"), "rejected_by_classifier": k("rejected by classifier"),
            "wrong_class": k("wrong class"),
            "detector_recall": round(found / len(scored), 4) if scored else "",
            "classifier_accuracy_on_found": round(k("correct") / found, 4) if found else "",
            "end_to_end_rate": round(k("correct") / len(scored), 4) if scored else "",
            "false_alarms_background": fa["background"], "false_alarms_wrong_class": fa["wrong class"],
            "false_alarms_not_in_gtsrb": fa["not in GTSRB"],
            "false_alarms_per_image": round(alarms / n_frames, 4) if n_frames else ""}


def group_label(s: dict) -> str:
    if s["cls"] in (1, 2, 3):
        return f"{s['group']} ({s['shape']})"
    return s["group"]


def breakdown(frames, signs, outputs) -> list[dict]:
    """The 'all' row, then per weather, distance bin and class (speed limits per shape)."""
    rows = [{"group_type": "all", "group": "all", **summary(signs, outputs, len(frames))}]
    for weather in WEATHERS:
        n = sum(f["weather"] == weather for f in frames)
        if n:
            rows.append({"group_type": "weather", "group": weather,
                         **summary([s for s in signs if s["weather"] == weather],
                                   [o for o in outputs if o["weather"] == weather], n)})
    for distance in DISTANCES:
        sel = [s for s in signs if s["cls"] >= 0 and s["distance_bin"] == distance]
        if sel:
            rows.append({"group_type": "distance", "group": distance, **summary(sel, [], 0)})
    labels = sorted({group_label(s) for s in signs if s["cls"] >= 0}, key=lambda g: (int(g.split()[0]), g))
    for label in labels:
        rows.append({"group_type": "class", "group": label,
                     **summary([s for s in signs if s["cls"] >= 0 and group_label(s) == label], [], 0)})
    other = [s for s in signs if s["cls"] < 0]
    if other:
        found = sum(s["found"] for s in other)
        rows.append({"group_type": "class", "group": NOT_IN_GTSRB, "signs": len(other), "found": found,
                     "missed_by_detector": len(other) - found, "detector_recall": round(found / len(other), 4),
                     "note": "detector only"})
    for row in rows:  # the distance and class rows have no false alarms (they belong to frames)
        if row["group_type"] in ("distance", "class"):
            for key in ("frames", "false_alarms_background", "false_alarms_wrong_class",
                        "false_alarms_not_in_gtsrb", "false_alarms_per_image"):
                row[key] = ""
    return rows


def notes(rows: list[dict], model: str, split: str) -> None:
    for row in rows:
        parts = [row.get("note", "")] if row.get("note") else []
        if model == "carla_ft" and split == "val":
            parts.append("optimistic: carla_ft chose its epoch on val")
        if row["group_type"] == "class" and row["group"] != NOT_IN_GTSRB and isinstance(row["signs"], int) \
                and row["signs"] < 100:
            parts.append("indicative (under 100 signs)")
        if row["group"].startswith("2 ") and split == "test":
            parts.append("not fully blind: Member 1 compared 4 classifiers on Town15 and added synthetic plates "
                         "after class 2 failed there (about 10 physical signs)")
        row["note"] = "; ".join(parts)


# ---------------------------------------------------------------- results files
def save_results(path: Path, new_rows: list[dict]) -> None:
    """Replace the rows of the same models and split, keep the others."""
    keys = {(r["models"], r["split"]) for r in new_rows}
    old = [r for r in read_csv(path) if (r["models"], r["split"]) not in keys]
    order = {"val": 0, "test": 1}
    rows = sorted(old + new_rows, key=lambda r: (order.get(r["split"], 2), list(MODELS).index(r["models"])
                                                  if r["models"] in MODELS else 9))
    write_csv(path, rows, RESULT_COLUMNS)


def choose(sweep_rows: list[dict]) -> dict:
    rows = [r for r in sweep_rows if r["models"] == CHOOSE_WITH]
    best = max(r["end_to_end_rate"] for r in rows)
    near = [r for r in rows if r["end_to_end_rate"] >= best - TIE]
    return min(near, key=lambda r: (r["false_alarms_per_image"], -r["det_threshold"], r["cls_threshold"]))


def gtsdb_table(args, rows: list[dict], choice: dict) -> None:
    gtsdb = read_csv(REPO_ROOT / "report" / "results" / "m2_pipeline_eval.csv")
    out = []
    for model in MODELS:
        for r in gtsdb:
            if r["classifier"] == GTSDB_NAMES[model] and abs(float(r["det_threshold"]) - choice["det_threshold"]) < 1e-9 \
                    and abs(float(r["cls_threshold"]) - choice["cls_threshold"]) < 1e-9:
                out.append({"dataset": "GTSDB val (real photos)", "models": model, "signs": r["signs"],
                            "images": r["images"], "detector_recall": r["detector_recall"],
                            "end_to_end_rate": r["end_to_end_rate"],
                            "false_alarms_per_image": r["false_alarms_per_image"],
                            "note": "m2_pipeline_eval.csv; images with at least one sign"})
        for r in rows:
            if r["models"] == model and r["group_type"] == "all":
                out.append({"dataset": f"CARLA {r['split']}", "models": model, "signs": r["signs"],
                            "images": r["frames"], "detector_recall": r["detector_recall"],
                            "end_to_end_rate": r["end_to_end_rate"],
                            "false_alarms_per_image": r["false_alarms_per_image"], "note": r["note"]})
    for row in out:
        row.update(det_threshold=choice["det_threshold"], cls_threshold=choice["cls_threshold"])
    write_csv(args.results / "sim_to_real_gtsdb.csv", out,
              ["dataset", "models", "det_threshold", "cls_threshold", "signs", "images", "detector_recall",
               "end_to_end_rate", "false_alarms_per_image", "note"])


# ---------------------------------------------------------------- failure figure
def failures(args, model: str, frames, signs, outputs, names: dict) -> None:
    import cv2

    per = defaultdict(lambda: {"missed": 0, "wrong class": 0, "false box": 0, "worst": 0.0})
    for s in signs:
        if s["cls"] >= 0 and s["where"] == "missed by detector":
            per[s["image"]]["missed"] += 1
        elif s["cls"] >= 0 and s["where"] == "wrong class":
            per[s["image"]]["wrong class"] += 1
            per[s["image"]]["worst"] = max(per[s["image"]]["worst"], s["conf"])
    for o in outputs:
        if o["kind"] == "background":
            per[o["image"]]["false box"] += 1
            per[o["image"]]["worst"] = max(per[o["image"]]["worst"], o["conf"])
    ranked = sorted(per.items(), key=lambda kv: (-(kv[1]["missed"] + kv[1]["wrong class"] + kv[1]["false box"]),
                                                 -kv[1]["worst"], kv[0]))[:12]
    rows, tiles = [], []
    weather = {f["image"]: f["weather"] for f in frames}
    for image, count in ranked:
        bgr = cv2.cvtColor(read_rgb(args.data / image), cv2.COLOR_RGB2BGR)
        for s in (s for s in signs if s["image"] == image):
            x0, y0, x1, y1 = s["box"]
            if s["cls"] < 0:
                continue
            color, text = {"missed by detector": ((0, 0, 255), "MISSED"),
                           "wrong class": ((0, 140, 255), f"WRONG: {names.get(s['pred_cls'], s['pred_cls'])}"),
                           "rejected by classifier": ((200, 200, 0), "low conf"),
                           "correct": ((0, 200, 0), "ok")}[s["where"]]
            cv2.rectangle(bgr, (x0 - 3, y0 - 3), (x1 + 3, y1 + 3), color, 3)
            cv2.putText(bgr, f"{text} (true {s['cls']})", (x0, max(18, y0 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        color, 2, cv2.LINE_AA)
        for o in (o for o in outputs if o["image"] == image and o["kind"] == "background"):
            x0, y0, x1, y1 = o["box"]
            cv2.rectangle(bgr, (x0, y0), (x1, y1), (255, 0, 255), 3)
            cv2.putText(bgr, f"FALSE: {names.get(o['cls'], o['cls'])} {o['conf']:.2f}", (x0, max(18, y0 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2, cv2.LINE_AA)
        tile = cv2.resize(bgr, (640, 360))
        caption = (f"{Path(image).stem} ({weather[image]}): missed {count['missed']}, "
                   f"wrong class {count['wrong class']}, false box {count['false box']}")
        cv2.rectangle(tile, (0, 0), (640, 22), (0, 0, 0), -1)
        cv2.putText(tile, caption, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
        rows.append({"models": model, "image": image, "weather": weather[image], **{k: count[k] for k in
                     ("missed", "wrong class", "false box")}})
    if not tiles:
        return
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    figure = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)])
    args.figures.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.figures / f"m3_failures_{model}.png"), figure)
    write_csv(args.results / f"m3_failures_{model}.csv", rows,
              ["models", "image", "weather", "missed", "wrong class", "false box"])


# ---------------------------------------------------------------- steps
def step_sweep(args) -> None:
    det_md5, cls_md5 = model_ids(args)
    frames, gt = load_split(args.data, "val", args.limit)
    cache = cached_run(args, "val", frames, det_md5, cls_md5)
    sweep = []
    for model in args.models:
        for t in args.det_thresholds:
            for c in args.cls_thresholds:
                signs, outputs = evaluate(frames, gt, cache, model, t, c)
                sweep.append({"models": model, "split": "val", "det_threshold": t, "cls_threshold": c,
                              **summary(signs, outputs, len(frames)), "detector_md5": det_md5,
                              "classifier_md5": cls_md5[model],
                              "note": "choice" if model == CHOOSE_WITH else "information only (optimistic)"})
    write_csv(args.results / "sim_to_real_sweep_val.csv", sweep, ["models", "split", "det_threshold",
              "cls_threshold"] + [c for c in RESULT_COLUMNS if c in sweep[0] and c not in
                                  ("models", "split", "det_threshold", "cls_threshold")])
    if CHOOSE_WITH not in args.models:
        sys.exit(f"The thresholds are chosen with '{CHOOSE_WITH}': run the sweep with it.")
    best = choose(sweep)
    choice = {"det_threshold": best["det_threshold"], "cls_threshold": best["cls_threshold"],
              "chosen_with": CHOOSE_WITH, "split": "val", "end_to_end_rate": best["end_to_end_rate"],
              "false_alarms_per_image": best["false_alarms_per_image"],
              "rule": f"highest end-to-end rate of '{CHOOSE_WITH}' on val; within {TIE} of it the fewest false "
                      "alarms per image; then the higher detection threshold",
              "detector_md5": det_md5, "classifier_md5": cls_md5[CHOOSE_WITH],
              "date": datetime.now().strftime("%Y-%m-%d %H:%M")}
    write_csv(args.results / "sim_to_real_choice.csv", [choice], list(choice))
    print(f"\nChosen on val with '{CHOOSE_WITH}': detection {choice['det_threshold']}, classification "
          f"{choice['cls_threshold']} (end-to-end {choice['end_to_end_rate']}, "
          f"false alarms per image {choice['false_alarms_per_image']})")

    rows = []
    for model in args.models:
        signs, outputs = evaluate(frames, gt, cache, model, choice["det_threshold"], choice["cls_threshold"])
        part = breakdown(frames, signs, outputs)
        for r in part:
            r.update(models=model, split="val", det_threshold=choice["det_threshold"],
                     cls_threshold=choice["cls_threshold"], detector_md5=det_md5, classifier_md5=cls_md5[model])
        notes(part, model, "val")
        rows += part
    save_results(args.results / "sim_to_real.csv", rows)
    gtsdb_table(args, read_csv(args.results / "sim_to_real.csv"), choice)
    print_summary(rows)


def step_test(args) -> None:
    choices = read_csv(args.results / "sim_to_real_choice.csv")
    if not choices:
        sys.exit("No thresholds chosen yet. Run first: python -m carla_sim.experiments sweep")
    choice = {k: float(choices[0][k]) for k in ("det_threshold", "cls_threshold")}
    det_md5, cls_md5 = model_ids(args)
    log_path = args.results / "sim_to_real_test_runs.csv"
    log = read_csv(log_path)
    for model in args.models:
        done = [r for r in log if r["models"] == model and r["detector_md5"] == det_md5 and r["classifier_md5"]
                == cls_md5[model] and float(r["det_threshold"]) == choice["det_threshold"]
                and float(r["cls_threshold"]) == choice["cls_threshold"]]
        if done and not args.force:
            sys.exit(f"Test was already run for '{model}' with these weights and thresholds ({done[0]['date']}). "
                     "The test split is used once per configuration. Use --force only with a good reason.")
    frames, gt = load_split(args.data, "test", args.limit)
    cache = cached_run(args, "test", frames, det_md5, cls_md5)
    names = {int(r["gtsrb_id"]): r["name"] for r in read_csv(REPO_ROOT / "common" / "class_map.csv")}
    rows, runs = [], []
    for model in args.models:
        signs, outputs = evaluate(frames, gt, cache, model, choice["det_threshold"], choice["cls_threshold"])
        part = breakdown(frames, signs, outputs)
        for r in part:
            r.update(models=model, split="test", detector_md5=det_md5, classifier_md5=cls_md5[model], **choice)
        notes(part, model, "test")
        rows += part
        failures(args, model, frames, signs, outputs, names)
        runs.append({"date": datetime.now().strftime("%Y-%m-%d %H:%M"), "models": model, **choice,
                     "frames": len(frames), "forced": int(args.force), "detector_md5": det_md5,
                     "classifier_md5": cls_md5[model]})
    columns = ["date", "models", "det_threshold", "cls_threshold", "frames", "forced", "detector_md5",
               "classifier_md5"]
    write_csv(log_path, log + runs, columns)
    save_results(args.results / "sim_to_real.csv", rows)
    gtsdb_table(args, read_csv(args.results / "sim_to_real.csv"), {**choice})
    print_summary(rows)


def print_summary(rows: list[dict]) -> None:
    print("\nmodels    split  recall  cls acc on found  end-to-end  false alarms/image")
    for r in rows:
        if r["group_type"] == "all":
            print(f"{r['models']:9} {r['split']:5}  {r['detector_recall']:<6}  {r['classifier_accuracy_on_found']:<16}  "
                  f"{r['end_to_end_rate']:<10}  {r['false_alarms_per_image']}")
    print("\nEnd-to-end rate per class:")
    for r in rows:
        if r["group_type"] == "class":
            print(f"  {r['models']:9} {r['split']:5} {r['group']:36} {str(r.get('end_to_end_rate', '')) or '-':7} "
                  f"recall {r['detector_recall']}  ({r['signs']} signs)")


def step_speed_one(args) -> None:
    """One device: the current one (GPU if there is one) or, with --cpu, the CPU."""
    from detector.pipeline_eval import measure_speed
    import torch

    frames = [f for f in read_csv(args.data / "frames.csv") if f["split"] == "test"]
    images = [args.data / f["image"] for f in frames[::max(1, len(frames) // (args.speed_frames + 3))]]
    label = (f"GPU ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available()
             else f"CPU ({platform.processor() or platform.machine()}, {os.cpu_count()} threads)")
    row = measure_speed(images, args.speed_frames, label)
    row.update(detector_plus_classifier_ms=round(row["detect_ms"] + row["classify_ms"], 1),
               detector_md5=md5(DETECTOR_WEIGHTS), classifier_md5=md5(MODELS["carla_ft"]))
    print(json.dumps(row))


def step_speed(args) -> None:
    rows = []
    for cpu in (False, True):
        env = {**os.environ, **({"CUDA_VISIBLE_DEVICES": "-1"} if cpu else {})}
        cmd = [sys.executable, "-m", "carla_sim.experiments", "speed-one", "--data", str(args.data),
               "--speed-frames", str(args.speed_frames)]
        result = subprocess.run(cmd, env=env, capture_output=True, text=True, cwd=REPO_ROOT)
        if result.returncode != 0:
            sys.exit(result.stderr[-2000:])
        rows.append(json.loads(result.stdout.strip().splitlines()[-1]))
    for row in rows:
        row["frames"] = f"CARLA test, 1280 x 720, {row.pop('images')} frames"
        row["under_25_ms"] = int(row["detector_plus_classifier_ms"] < GPU_BUDGET_MS)
    write_csv(args.results / "m3_speed.csv", rows, ["device", "frames", "detect_ms", "crop_ms", "classify_ms",
              "total_ms", "detector_plus_classifier_ms", "under_25_ms", "detector_md5", "classifier_md5"])
    for row in rows:
        print(f"{row['device']}: detect {row['detect_ms']} ms, crop {row['crop_ms']} ms, classify "
              f"{row['classify_ms']} ms, detector + classifier {row['detector_plus_classifier_ms']} ms")
    gpu = rows[0]
    if gpu["device"].startswith("GPU") and not gpu["under_25_ms"]:
        print(f"Tell Member 2: detector + classifier take {gpu['detector_plus_classifier_ms']} ms on the GPU, "
              f"more than about {GPU_BUDGET_MS:.0f} ms.")


def step_false_alarms(args) -> None:
    """Class given to each background false alarm, from the cached outputs of runs already made.

    Reports the logged runs only (val sweep at the chosen thresholds and the logged test runs);
    nothing is chosen from it, so it does not count as a new test run.
    """
    choices = read_csv(args.results / "sim_to_real_choice.csv")
    if not choices:
        sys.exit("No thresholds chosen yet. Run first: python -m carla_sim.experiments sweep")
    t, c = (float(choices[0][k]) for k in ("det_threshold", "cls_threshold"))
    tested = {r["models"] for r in read_csv(args.results / "sim_to_real_test_runs.csv")}
    det_md5, cls_md5 = model_ids(args)
    names = {int(r["gtsrb_id"]): r["name"] for r in read_csv(REPO_ROOT / "common" / "class_map.csv")}
    rows = []
    for split in ("val", "test"):
        frames, gt = load_split(args.data, split, args.limit)
        path = args.data / "experiments_cache" / f"{split}_{len(frames)}_{det_md5[:8]}_{min(DET_THRESHOLDS)}.json"
        if not path.exists():
            continue
        cache = json.loads(path.read_text())
        for model in args.models:
            if split == "test" and model not in tested:
                continue
            if cache["cls"].get(model, {}).get("md5") != cls_md5[model]:
                continue
            _, outputs = evaluate(frames, gt, cache, model, t, c)
            alarms = [o for o in outputs if o["kind"] == "background"]
            for cls, n in Counter(o["cls"] for o in alarms).most_common():
                rows.append({"models": model, "split": split, "det_threshold": t, "cls_threshold": c,
                             "predicted_class": cls, "name": names.get(cls, cls), "false_alarms": n,
                             "share": round(n / len(alarms), 3), "detector_md5": det_md5,
                             "classifier_md5": cls_md5[model]})
    write_csv(args.results / "sim_to_real_false_alarm_classes.csv", rows,
              ["models", "split", "det_threshold", "cls_threshold", "predicted_class", "name", "false_alarms",
               "share", "detector_md5", "classifier_md5"])
    for r in rows[:40]:
        print(f"{r['models']:9} {r['split']:5} {r['name']:38} {r['false_alarms']:4d}  ({r['share']:.0%})")


def main(argv=None) -> None:
    args = parse_args(argv)
    {"sweep": step_sweep, "test": step_test, "speed": step_speed, "speed-one": step_speed_one,
     "false-alarms": step_false_alarms}[args.step](args)
    if args.step != "speed-one":
        print("\nDONE.")


if __name__ == "__main__":
    main()
