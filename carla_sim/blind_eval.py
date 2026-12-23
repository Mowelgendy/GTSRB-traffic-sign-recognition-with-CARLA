"""The current pipeline on the blind towns: carla_extra extra_val (issue M3-08).

No CARLA server needed. Run from the repository root (GPU recommended, CPU works):

    python -m carla_sim.blind_eval            # all four model pairs, then the reference run
    python -m carla_sim.blind_eval --final    # issue M3-13: the final classifier against the one of M3-08
    python -m carla_sim.blind_eval --dummy    # code check with common/dummies.py, writes nothing to report/

extra_val = Town02, Town03 and Town10HD (600 frames): no model has trained on these towns.
extra_test (Town01) and carla_full test (Town15) are never opened here.

Models (found by their md5, so the file names do not matter):
    detectors    baseline  best_n1280.pt     (M2-04, never trained on CARLA)
                 round1    best_carla_r1.pt  (M2-07, carla_full train + GTSDB train)
    classifiers  best_carla  best_carla.pt / best.pt  (fine-tuned on CARLA crops)
                 best_gtsrb  best_gtsrb.pt            (GTSRB only)
                 best_carla_v2  best_carla_v2.pt / best.pt  (M1-08, final; only with --final)
Thresholds: the deployed ones, detection 0.10 and classification 0.50 (common/interface.py).
Nothing is chosen on extra_val.

The decision rule was written before the numbers: report/m3_blind_decision_rule.md. The decision
uses the current pipeline (round1 + best_carla); the other pairs are for comparison.

Counting rules: as carla_sim/experiments.py (M3-07). Label boxes of 16 px or more make the
headline; 8 to 15 px boxes are reported on their own line ("8-15 px"). All label boxes take part
in the matching, so finding a small sign is never a false alarm.

Hand check: carla_sim/blind_review.csv says what every false alarm of the current pipeline really is
(looked at by eye after the run). Many are real signs read correctly that have no label, because
collect.py labels signs from 5 m on and not when they are cut by the frame edge. The raw counts stay
as they are; the checked number stands next to them, and the failure figure skips correct readings.

Writes to report/results/ (every file has the md5 of the weights):
    m3_blind_detector.csv        detector recall per size, shape, sign type, weather, distance
    m3_blind_pipeline.csv        end-to-end rate, classifier accuracy on found boxes, per class,
                                 weather and distance; false alarms per image
    m3_blind_false_alarms.csv    the 12 most confident false alarms of every model pair
    m3_blind_unknown_plates.csv  speed limits 40 and 90 read as a GTSRB class, confidences
    m3_blind_reference.csv       round1 + best_carla on carla_full val (for reference)
    m3_blind_gaps.csv            the gaps found with the decision rule, or "no gap"
    m3_blind_failures.csv        12 failure frames (6 misses, 6 wrong readings or false boxes)
and report/figures/m3_blind_failures.png.

--final (M3-13) runs round1 with best_carla (before) and best_carla_v2 (after) on the same saved
detections. It first checks that best_carla gives the M3-08 counts again, and stops if it does not.
Plates without a type are on their own line and never a gap. It leaves the m3_blind_* files alone and writes
    m3_final_blind_before_after.csv  the main numbers, before and after, with the limits of the issue
    m3_final_blind_pipeline.csv, m3_final_blind_detector.csv, m3_final_blind_unknown_plates.csv
    m3_final_blind_false_alarms.csv  every false alarm of both classifiers, checked by eye
Cache: data/carla_extra/experiments_cache/ (not in git).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from carla_sim import experiments as ex
from carla_sim.collect import read_csv
from common.interface import CLASSIFICATION_THRESHOLD, DETECTION_THRESHOLD, Box
from common.utils import crop_with_margin

ROOT = ex.REPO_ROOT
T_DET, T_CLS = DETECTION_THRESHOLD, CLASSIFICATION_THRESHOLD
SPLIT = "extra_val"
HEADLINE_PX = 16
SIZES = ["16+ px", "8-15 px"]
DETECTORS = {  # name: (md5, files to look at)
    "baseline": ("747c6d7075fd54bee6b5d65d070c4dbd", ["detector/weights/best_n1280.pt", "detector/weights/best.pt"]),
    "round1": ("2e3609a303cd8010901f325a0d818cc9", ["detector/weights/best_carla_r1.pt", "detector/weights/best.pt"]),
}
CLASSIFIERS = {
    "best_carla": ("52956d1dd301c16476a051d5d22d4479", ["classifier/weights/best_carla.pt",
                                                         "classifier/weights/best.pt"]),
    "best_gtsrb": ("85543bf6381b9d76533a50900ef12adf", ["classifier/weights/best_gtsrb.pt",
                                                         "classifier/weights/best.pt"]),
    "best_carla_v2": ("6e317ca80ae05ce30b6fd11365a3cf73", ["classifier/weights/best_carla_v2.pt",
                                                            "classifier/weights/best.pt"]),
}
M3_08_CLASSIFIERS = ("best_carla", "best_gtsrb")   # a run without --final measures these two
FINAL_CLASSIFIERS = ("best_carla", "best_carla_v2")  # --final: before, after
CURRENT = ("round1", "best_carla")  # the pipeline that decides
DETECTOR_GAP = (30, 0.90)           # at least 30 boxes of 16 px or more, recall below 0.90
CLASSIFIER_GAP = (30, 0.95)         # at least 30 found boxes of 16 px or more, accuracy below 0.95
UNKNOWN_GAP = 0.05                  # at least 5% of the found 40/90 plates read with confidence >= 0.50
UNKNOWN_TYPES = ("40", "90")
SHAPES = ["round", "rectangle", "octagon", "triangle", "unknown"]
TYPES = ["30", "40", "60", "90", "stop", "yield", "untyped"]
DISTANCES = ["5-10 m", "10-20 m", "20-30 m", "over 30 m"]
REVIEW = ROOT / "carla_sim" / "blind_review.csv"
CORRECT = "real sign, read correctly"
DETECTOR_COLUMNS = ["detector", "size", "group_type", "group", "label_boxes", "found", "missed", "detector_recall",
                    "median_distance_m", "gap", "detector_md5"]
PIPELINE_COLUMNS = ["detector", "classifier", "size", "group_type", "group", "signs", "found", "correct",
                    "missed_by_detector", "rejected_by_classifier", "wrong_class", "detector_recall",
                    "classifier_accuracy_on_found", "end_to_end_rate", "frames", "false_alarms_background",
                    "false_alarms_wrong_class", "false_alarms_not_in_gtsrb", "false_alarms_per_image", "gap", "note",
                    "det_threshold", "cls_threshold", "detector_md5", "classifier_md5"]
CONF_BINS = [(0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 0.9), (0.9, 1.01)]


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "carla_extra", help="data/carla_extra")
    ap.add_argument("--reference-data", type=Path, default=ROOT / "data" / "carla_full",
                    help="data/carla_full (its val split is the reference)")
    ap.add_argument("--results", type=Path, default=ROOT / "report" / "results", help="results folder")
    ap.add_argument("--figures", type=Path, default=ROOT / "report" / "figures", help="figures folder")
    ap.add_argument("--dummy", action="store_true",
                    help="code check with the dummy models; results go to a temporary folder")
    ap.add_argument("--limit", type=int, default=None, help="only the first N frames (for tests)")
    ap.add_argument("--final", action="store_true",
                    help="issue M3-13: round1 with best_carla (before) and best_carla_v2 (after), m3_final_blind_*.csv")
    ap.add_argument("--no-reference", action="store_true", help="skip the carla_full val reference run")
    return ap.parse_args(argv)


# ---------------------------------------------------------------- weights
def find_weights(table: dict, dummy: bool) -> dict[str, tuple[Path, str]]:
    """name -> (file, md5). Each file is recognised by its md5, not by its name."""
    if dummy:
        return {name: (Path(f"{name}.pt"), "dummy-" + name) for name in table}
    found, missing = {}, []
    for name, (digest, files) in table.items():
        for f in files:
            path = ROOT / f
            if path.exists() and ex.md5(path) == digest:
                found[name] = (path, digest)
                break
        else:
            missing.append(f"{name}: md5 {digest}, expected at {files[0]}")
    if missing:
        sys.exit("Weights not found (see issues M3-08 and M3-13 for the Drive files):\n  " + "\n  ".join(missing))
    return found


# ---------------------------------------------------------------- data
def short_type(type_id: str) -> str:
    t = type_id.replace("traffic.", "").replace("speed_limit.", "")
    return "untyped" if t in ("untyped", "unknown") else t


def load_extra(data: Path, limit: int | None):
    """extra_val frames and label boxes with class, type, shape, size, distance and weather."""
    frames = [f for f in read_csv(data / "frames.csv") if f["split"] == SPLIT]
    if not frames:
        sys.exit(f"No {SPLIT} frames in {data / 'frames.csv'}. Unzip carla_extra.zip into data/.")
    if limit:
        frames = frames[:limit]
    keep = {f["image"] for f in frames}
    gt = defaultdict(list)
    for b in read_csv(data / "boxes.csv"):
        if b["image"] not in keep:
            continue
        x, y, w, h = (int(float(b[k])) for k in ("box_x", "box_y", "box_w", "box_h"))
        gt[b["image"]].append({
            "cls": int(b["class_id"]) if b["in_gtsrb"] == "1" and b["class_id"] else -1,
            "type": short_type(b["type_id"]), "shape": b["shape"] or "unknown",
            "distance_bin": b["distance_bin"], "distance_m": float(b["distance_m"] or 0), "width": w,
            "size": SIZES[0] if w >= HEADLINE_PX else SIZES[1], "box": (x, y, x + w, y + h)})
    return frames, gt


def load_review() -> dict:
    """(image, box x, box y, class) -> (verdict, what it is), checked by eye."""
    return {(r["image"], int(r["box_x"]), int(r["box_y"]), int(r["class"])): (r["verdict"], r["what_it_is"])
            for r in read_csv(REVIEW)}


def verdict(review: dict, o: dict) -> tuple[str, str]:
    return review.get((o["image"], int(o["box"][0]), int(o["box"][1]), int(o["cls"])), ("", ""))


def class_label(s: dict, names: dict) -> str:
    name = names.get(s["cls"], str(s["cls"]))
    return f"{s['cls']} {name} ({s['shape']})" if s["cls"] in (1, 2, 3) else f"{s['cls']} {name}"


# ---------------------------------------------------------------- tables
def ratio(a: int, b: int):
    return round(a / b, 4) if b else ""


def detector_rows(det: str, det_md5: str, signs: list[dict]) -> list[dict]:
    rows = []
    for size in SIZES:
        sel = [s for s in signs if s["size"] == size]
        groups = [("all", "all signs", sel), ("all", "GTSRB classes only", [s for s in sel if s["cls"] >= 0])]
        groups += [("shape", v, [s for s in sel if s["shape"] == v]) for v in SHAPES]
        groups += [("sign type", v, [s for s in sel if s["type"] == v]) for v in TYPES]
        groups += [("weather", v, [s for s in sel if s["weather"] == v]) for v in ex.WEATHERS]
        groups += [("distance", v, [s for s in sel if s["distance_bin"] == v]) for v in DISTANCES]
        typed = [s for s in sel if s["type"] != "untyped"]  # information only, never a gap (added after the run)
        groups += [("typed signs only", "all", typed)]
        groups += [("typed signs only", v, [s for s in typed if s["weather"] == v]) for v in ex.WEATHERS]
        groups += [("typed signs only", v, [s for s in typed if s["distance_bin"] == v]) for v in DISTANCES]
        for group_type, group, g in groups:
            if not g:
                continue
            found = sum(s["found"] for s in g)
            recall = found / len(g)
            gap = (size == SIZES[0] and group_type not in ("all", "typed signs only") and len(g) >= DETECTOR_GAP[0]
                   and recall < DETECTOR_GAP[1])
            rows.append({"detector": det, "size": size, "group_type": group_type, "group": group,
                         "label_boxes": len(g), "found": found, "missed": len(g) - found,
                         "detector_recall": round(recall, 4), "median_distance_m": round(float(np.median(
                             [s["distance_m"] for s in g])), 1),
                         "gap": "detector gap" if gap else "", "detector_md5": det_md5})
    return rows


def pipeline_summary(sel: list[dict]) -> dict:
    k = lambda w: sum(s["where"] == w for s in sel)
    found = sum(s["found"] for s in sel)
    return {"signs": len(sel), "found": found, "correct": k("correct"), "missed_by_detector": k("missed by detector"),
            "rejected_by_classifier": k("rejected by classifier"), "wrong_class": k("wrong class"),
            "detector_recall": ratio(found, len(sel)), "classifier_accuracy_on_found": ratio(k("correct"), found),
            "end_to_end_rate": ratio(k("correct"), len(sel))}


def false_alarm_counts(outputs: list[dict], n_frames: int) -> dict:
    fa = Counter(o["kind"] for o in outputs)
    alarms = fa["background"] + fa["wrong class"] + fa["not in GTSRB"]
    return {"frames": n_frames, "false_alarms_background": fa["background"],
            "false_alarms_wrong_class": fa["wrong class"], "false_alarms_not_in_gtsrb": fa["not in GTSRB"],
            "false_alarms_per_image": ratio(alarms, n_frames)}


def pipeline_rows(det, clf, md5s, frames, signs, outputs, names) -> list[dict]:
    rows = []
    for size in SIZES:
        sel = [s for s in signs if s["size"] == size and s["cls"] >= 0]
        if not sel:
            continue
        row = {"group_type": "all", "group": "all", **pipeline_summary(sel)}
        if size == SIZES[0]:  # false alarms belong to frames, not to a size: given once
            row.update(false_alarm_counts(outputs, len(frames)))
            row["note"] = "false alarms: all outputs of all 600 frames"
        rows.append(row)
        labels = sorted({class_label(s, names) for s in sel}, key=lambda g: (int(g.split()[0]), g))
        for label in labels:
            part = [s for s in sel if class_label(s, names) == label]
            r = {"group_type": "class", "group": label, **pipeline_summary(part)}
            gap = (size == SIZES[0] and r["found"] >= CLASSIFIER_GAP[0] and r["classifier_accuracy_on_found"] != ""
                   and r["classifier_accuracy_on_found"] < CLASSIFIER_GAP[1])
            r["gap"] = "classifier gap" if gap else ""
            rows.append(r)
        for weather in ex.WEATHERS:
            part = [s for s in sel if s["weather"] == weather]
            if part:
                r = {"group_type": "weather", "group": weather, **pipeline_summary(part)}
                if size == SIZES[0]:
                    r.update(false_alarm_counts([o for o in outputs if o["weather"] == weather],
                                                sum(f["weather"] == weather for f in frames)))
                rows.append(r)
        for distance in DISTANCES:
            part = [s for s in sel if s["distance_bin"] == distance]
            if part:
                rows.append({"group_type": "distance", "group": distance, **pipeline_summary(part)})
        for r in rows:
            r.setdefault("size", size)
    for r in rows:
        r.update(detector=det, classifier=clf, det_threshold=T_DET, cls_threshold=T_CLS,
                 detector_md5=md5s[0], classifier_md5=md5s[1])
    return rows


def false_alarm_rows(det, clf, md5s, gt, outputs, names, review, top=12) -> list[dict]:
    alarms = [o for o in outputs if o["kind"] in ("background", "wrong class", "not in GTSRB")]
    alarms.sort(key=lambda o: (-o["conf"], -o["score"], o["image"]))
    rows = []
    for rank, o in enumerate(alarms[:top], 1):
        g = gt[o["image"]][o["gt"]] if o["gt"] >= 0 else None
        x0, y0, x1, y1 = o["box"]
        rows.append({"detector": det, "classifier": clf, "rank": rank, "image": o["image"], "weather": o["weather"],
                     "kind": o["kind"], "box_x": x0, "box_y": y0, "box_w": x1 - x0, "box_h": y1 - y0,
                     "detector_score": round(o["score"], 4), "class": o["cls"], "name": names.get(o["cls"], ""),
                     "confidence": round(o["conf"], 4), "true_sign": (g["type"] + f" ({g['shape']})") if g else "",
                     "true_width_px": g["width"] if g else "", "checked_by_eye": verdict(review, o)[0],
                     "what_it_is": verdict(review, o)[1], "detector_md5": md5s[0], "classifier_md5": md5s[1]})
    return rows


def unknown_rows(det, clf, md5s, signs, names) -> list[dict]:
    rows = []
    for size in SIZES:
        for types, label in ((UNKNOWN_TYPES, "speed limits 40 and 90"), (("untyped",), "plates without a type")):
            sel = [s for s in signs if s["size"] == size and s["type"] in types]
            if not sel:
                continue
            found = [s for s in sel if s["found"]]
            passed = [s for s in found if s["conf"] is not None and s["conf"] >= T_CLS]
            share = len(passed) / len(found) if found else 0.0
            gap = size == SIZES[0] and types == UNKNOWN_TYPES and found and share >= UNKNOWN_GAP
            top = Counter(names.get(s["pred_cls"], s["pred_cls"]) for s in passed).most_common(3)
            row = {"detector": det, "classifier": clf, "size": size, "plates": label, "label_boxes": len(sel),
                   "found": len(found), "read_as_gtsrb_conf_ge_050": len(passed),
                   "share_of_found": round(share, 4) if found else "",
                   "gap": "classifier gap" if gap else "",
                   "top_classes": "; ".join(f"{n} {c}" for n, c in top)}
            for lo, hi in CONF_BINS:
                row[f"conf_{lo:.2f}_{min(hi, 1.0):.2f}"] = sum(lo <= (s["conf"] or 0.0) < hi for s in found)
            row.update(detector_md5=md5s[0], classifier_md5=md5s[1])
            rows.append(row)
    return rows


def gap_rows(det_rows, pipe_rows, unk_rows) -> list[dict]:
    rows = []
    for r in det_rows:
        if r["gap"]:
            rows.append({"detector": r["detector"], "classifier": "", "gap": "detector gap (M2-12)",
                         "group": f"{r['group_type']}: {r['group']}", "boxes": r["label_boxes"],
                         "value": f"recall {r['detector_recall']}", "rule": "at least 30 boxes, recall below 0.90"})
    for r in pipe_rows:
        if r.get("gap"):
            rows.append({"detector": r["detector"], "classifier": r["classifier"], "gap": "classifier gap (M1-08)",
                         "group": f"class: {r['group']}", "boxes": r["found"],
                         "value": f"accuracy on found {r['classifier_accuracy_on_found']}",
                         "rule": "at least 30 found boxes, accuracy below 0.95"})
    for r in unk_rows:
        if r["gap"]:
            rows.append({"detector": r["detector"], "classifier": r["classifier"], "gap": "classifier gap (M1-08)",
                         "group": r["plates"], "boxes": r["found"],
                         "value": f"{r['share_of_found']} read as a GTSRB class with confidence >= 0.50",
                         "rule": "at least 5% of the found unknown plates"})
    for r in rows:
        current = r["detector"] == CURRENT[0] and r["classifier"] in ("", CURRENT[1])
        r["decides"] = "yes" if current else "comparison only"
    if not any(r["decides"] == "yes" for r in rows):
        rows.insert(0, {"detector": CURRENT[0], "classifier": CURRENT[1], "gap": "no gap", "group": "", "boxes": "",
                        "value": "", "rule": "decision rule of report/m3_blind_decision_rule.md", "decides": "yes"})
    return rows


# ---------------------------------------------------------------- failure frames
def failure_frames(args, frames, signs, outputs, gt, names, review) -> list[dict]:
    """6 missed signs (at random, seed 42) and the 6 most confident wrong readings or false boxes,
    all of 16 px or more, each from another frame, for the current pipeline."""
    weather = {f["image"]: f["weather"] for f in frames}
    missed = [s for s in signs if s["size"] == SIZES[0] and s["where"] == "missed by detector"]
    random.Random(42).shuffle(missed)
    picks, used = [], set()
    for s in missed:
        if s["image"] not in used and len(picks) < 6:
            used.add(s["image"])
            picks.append({"failure": "missed", "image": s["image"], "box": s["box"], "sign": s["type"],
                          "shape": s["shape"], "width": s["width"], "distance": s["distance_bin"],
                          "text": f"MISSED {s['type']}"})
    wrong = []
    for s in signs:
        if s["size"] == SIZES[0] and s["cls"] >= 0 and s["where"] == "wrong class":
            wrong.append((s["conf"], {"failure": "wrong reading", "image": s["image"], "box": s["box"],
                                      "sign": s["type"], "shape": s["shape"], "width": s["width"],
                                      "distance": s["distance_bin"],
                                      "text": f"WRONG: {names.get(s['pred_cls'], s['pred_cls'])} {s['conf']:.2f}"}))
    for o in outputs:
        if verdict(review, o)[0] == CORRECT:
            continue
        x0, y0, x1, y1 = o["box"]
        g = gt[o["image"]][o["gt"]] if o["gt"] >= 0 else None
        if o["kind"] == "background" and x1 - x0 >= HEADLINE_PX:
            wrong.append((o["conf"], {"failure": "false box", "image": o["image"], "box": o["box"], "sign": "",
                                      "shape": "", "width": x1 - x0, "distance": "",
                                      "text": f"FALSE: {names.get(o['cls'], o['cls'])} {o['conf']:.2f}"}))
        elif o["kind"] == "not in GTSRB" and g and g["size"] == SIZES[0]:
            wrong.append((o["conf"], {"failure": "wrong reading", "image": o["image"], "box": o["box"],
                                      "sign": g["type"], "shape": g["shape"], "width": g["width"],
                                      "distance": g["distance_bin"],
                                      "text": f"READ {g['type']} AS {names.get(o['cls'], o['cls'])} {o['conf']:.2f}"}))
    wrong.sort(key=lambda t: (-t[0], t[1]["image"]))
    n_wrong = 0
    for _, w in wrong:
        if w["image"] not in used and n_wrong < 6:
            used.add(w["image"])
            picks.append(w)
            n_wrong += 1
    for p in picks:
        p["weather"] = weather[p["image"]]
    return picks


def draw_failures(args, picks: list[dict]) -> None:
    import cv2

    tiles = []
    for p in picks:
        bgr = cv2.cvtColor(ex.read_rgb(args.data / p["image"]), cv2.COLOR_RGB2BGR)
        clean = bgr.copy()  # the enlarged view shows the sign without the marks
        x0, y0, x1, y1 = (int(v) for v in p["box"])
        color = (0, 0, 255) if p["failure"] == "missed" else (255, 0, 255)
        cv2.rectangle(bgr, (x0 - 4, y0 - 4), (x1 + 4, y1 + 4), color, 3)
        cv2.putText(bgr, p["text"], (max(0, x0 - 40), max(20, y0 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2,
                    cv2.LINE_AA)
        h, w = bgr.shape[:2]
        side = max(80, 3 * max(x1 - x0, y1 - y0))  # enlarged view of the failure, bottom right of the tile
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        zx0, zy0 = min(max(0, cx - side // 2), max(0, w - side)), min(max(0, cy - side // 2), max(0, h - side))
        zoom = cv2.resize(clean[zy0:zy0 + side, zx0:zx0 + side], (170, 170), interpolation=cv2.INTER_NEAREST)
        f = 170 / side
        cv2.rectangle(zoom, (int((x0 - zx0) * f) - 2, int((y0 - zy0) * f) - 2),
                      (int((x1 - zx0) * f) + 2, int((y1 - zy0) * f) + 2), color, 1)
        tile = cv2.resize(bgr, (640, 360))
        tile[360 - 174:358, 640 - 174:638] = cv2.copyMakeBorder(zoom, 1, 1, 1, 1, cv2.BORDER_CONSTANT,
                                                                 value=(255, 255, 255))
        caption = f"{Path(p['image']).stem} | {p['failure']} | {p['shape'] or '-'} | {p['weather']} | {p['width']} px"
        cv2.rectangle(tile, (0, 0), (640, 22), (0, 0, 0), -1)
        cv2.putText(tile, caption, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    if not tiles:
        return
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    args.figures.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.figures / "m3_blind_failures.png"),
                np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]))


# ---------------------------------------------------------------- the final models (M3-13)
def saved_detections(args, frames, det_md5: str, classifiers: dict) -> dict:
    """The detections saved by the M3-08 run, classified by all the given classifiers, the one of M3-08
    included, so its numbers are really measured again. The crops are cut from the saved boxes: all classifiers
    see the same crops and the detector does not run again. A second run reads the saved classifier outputs."""
    path = args.data / "experiments_cache" / f"{SPLIT}_{len(frames)}_{det_md5[:8]}_{T_DET}.json"
    if not path.exists():
        sys.exit(f"{path} not found: run python -m carla_sim.blind_eval first (M3-08).")
    cache = json.loads(path.read_text())
    if cache["detector_md5"] != det_md5 or len(cache["boxes"]) != len(frames):
        sys.exit(f"{path} belongs to another detector or other frames. Delete it and run the M3-08 step again.")
    if all(cache["cls"].get(name, {}).get("md5") == digest for name, (_, digest) in classifiers.items()):
        print("Using the saved classifier outputs of an earlier --final run.")
        return cache
    print("Cutting the crops from the saved boxes...", flush=True)
    found = {}
    for frame, boxes in zip(frames, cache["boxes"]):
        boxes = [b for b in boxes if b["crop"] >= 0]  # boxes under the threshold have no crop
        if boxes:
            rgb = ex.read_rgb(args.data / frame["image"])
            for b in boxes:
                box = Box(x=b["x"], y=b["y"], w=b["w"], h=b["h"], score=b["score"])
                found[b["crop"]] = crop_with_margin(rgb, box).copy()
    crops = [found[i] for i in range(len(found))]
    for name, (_, digest) in classifiers.items():
        cache["cls"][name] = {"md5": digest, "out": ex.classify_all(SimpleNamespace(dummy=False), name, crops)}
    path.write_text(json.dumps(cache))
    return cache


def same_as_m3_08(pipe_rows: list[dict], unk_rows: list[dict]) -> None:
    """Stops unless round1 + best_carla gives the counts of the M3-08 result files again."""
    counts = {"m3_blind_pipeline.csv": (pipe_rows, ("size", "group_type", "group"), (
                  "signs", "found", "correct", "missed_by_detector", "rejected_by_classifier", "wrong_class",
                  "false_alarms_background", "false_alarms_wrong_class", "false_alarms_not_in_gtsrb")),
              "m3_blind_unknown_plates.csv": (unk_rows, ("size", "plates"), (
                  "label_boxes", "found", "read_as_gtsrb_conf_ge_050"))}
    checked = 0
    for name, (new, keys, values) in counts.items():
        old = {tuple(r[k] for k in keys): r for r in read_csv(ROOT / "report" / "results" / name)
               if (r["detector"], r["classifier"]) == CURRENT}
        mine = {tuple(r[k] for k in keys): r for r in new if (r["detector"], r["classifier"]) == CURRENT}
        if old.keys() != mine.keys():
            sys.exit(f"NOT REPRODUCED: the rows of {name} differ. Nothing was written.")
        for key, row in old.items():
            for v in values:
                checked += 1
                if str(row[v]) != str(mine[key].get(v, "")):
                    sys.exit(f"NOT REPRODUCED: {name} {key} {v}: M3-08 {row[v]}, now {mine[key].get(v)}. "
                             "Nothing was written.")
    print(f"REPRODUCED: round1 + best_carla gives the M3-08 counts again ({checked} values compared).")


def final_run(args, frames, gt, detectors, classifiers, names, review) -> None:
    det = CURRENT[0]
    det_md5 = detectors[det][1]
    before, after = FINAL_CLASSIFIERS
    if args.dummy:
        _, _, cache = next(run_pairs(args, args.data, SPLIT, frames, gt, detectors, classifiers))
    else:
        ex.MODELS = {name: path for name, (path, _) in classifiers.items()}
        cache = saved_detections(args, frames, det_md5, classifiers)
    det_rows, pipe_rows, fa_rows, unk_rows, main_numbers = [], [], [], [], {}
    for clf, (_, clf_md5) in classifiers.items():
        md5s = (det_md5, clf_md5)
        signs, outputs = ex.evaluate(frames, gt, cache, clf, T_DET, T_CLS)
        if clf == before:  # the detector is the same for both; plates without a type on their own line
            typed = [s for s in signs if s["type"] != "untyped"]
            det_rows = [r for r in detector_rows(det, det_md5, typed) if r["group_type"] != "typed signs only"]
            for r in det_rows:
                r["group"] = "typed signs" if r["group"] == "all signs" else r["group"]
            for size in SIZES:
                g = [s for s in signs if s["type"] == "untyped" and s["size"] == size]
                if g:
                    k = sum(s["found"] for s in g)
                    det_rows.append({"detector": det, "size": size, "group_type": "plates without a type",
                                     "group": "never a gap (decision of M3-13)", "label_boxes": len(g), "found": k,
                                     "missed": len(g) - k, "detector_recall": round(k / len(g), 4),
                                     "median_distance_m": round(float(np.median([s["distance_m"] for s in g])), 1),
                                     "gap": "", "detector_md5": det_md5})
        rows = pipeline_rows(det, clf, md5s, frames, signs, outputs, names)
        alarms = false_alarm_rows(det, clf, md5s, gt, outputs, names, review, top=None)
        unknown = unknown_rows(det, clf, md5s, signs, names)
        correct = sum(a["checked_by_eye"] == CORRECT for a in alarms)
        unchecked = [a for a in alarms if not a["checked_by_eye"]]
        rows[0]["note"] += (f"; checked by eye: {correct} real signs read correctly, "
                            f"{len(alarms) - correct - len(unchecked)} real mistakes, {len(unchecked)} not checked yet")
        head = next(r for r in rows if r["group_type"] == "all" and r["size"] == SIZES[0])
        plates = next((r for r in unknown if r["size"] == SIZES[0] and r["plates"].startswith("speed")), None)
        numbers = {"detector recall": head["detector_recall"],
                   "classifier accuracy on found": head["classifier_accuracy_on_found"],
                   "end-to-end": head["end_to_end_rate"], "false alarms": len(alarms),
                   "false alarms per image": round(len(alarms) / len(frames), 4),
                   "false alarms: real signs read correctly": correct,
                   "false alarms: real mistakes": len(alarms) - correct - len(unchecked),
                   "false alarms: not checked by eye yet": len(unchecked)}
        if plates:
            numbers["found 90 plates read as a sign"] = plates["read_as_gtsrb_conf_ge_050"]
            numbers["found 90 plates read as a sign, share"] = plates["share_of_found"]
        for r in rows:
            if r["group_type"] == "class" and r["size"] == SIZES[0]:
                numbers[f"end-to-end, {r['group']}"] = r["end_to_end_rate"]
        small = next((r for r in rows if r["group_type"] == "all" and r["size"] == SIZES[1]), None)
        if small:
            numbers["end-to-end, 8-15 px (own line)"] = small["end_to_end_rate"]
        main_numbers[clf] = numbers
        pipe_rows += rows
        fa_rows += alarms
        unk_rows += unknown
    if not args.dummy and not args.limit:
        same_as_m3_08(pipe_rows, unk_rows)

    limits = {"end-to-end": ("at least 0.961", lambda v: v >= 0.961),
              "found 90 plates read as a sign, share": ("under 0.05", lambda v: v == "" or v < 0.05),
              "false alarms": ("not above 35 (0.058 per image)", lambda v: v <= 35)}
    table = []
    for metric in main_numbers[after]:
        rule, ok = limits.get(metric, ("", None))
        value = main_numbers[after][metric]
        table.append({"metric": metric, "before": main_numbers[before].get(metric, ""), "after": value, "limit": rule,
                      "result": "" if ok is None else ("pass" if ok(value) else "FAIL"), "detector_md5": det_md5,
                      "before_classifier_md5": classifiers[before][1], "after_classifier_md5": classifiers[after][1]})
    r = args.results
    ex.write_csv(r / "m3_final_blind_before_after.csv", table, list(table[0]))
    ex.write_csv(r / "m3_final_blind_pipeline.csv", pipe_rows, PIPELINE_COLUMNS)
    ex.write_csv(r / "m3_final_blind_detector.csv", det_rows, DETECTOR_COLUMNS)
    ex.write_csv(r / "m3_final_blind_unknown_plates.csv", unk_rows, list(unk_rows[0]) if unk_rows else ["detector"])
    ex.write_csv(r / "m3_final_blind_false_alarms.csv", fa_rows, list(fa_rows[0]) if fa_rows else ["detector"])

    print(f"\n{'round1 detector, 16 px or more':46} {before:>13} {after:>14}  limit")
    for t in table:
        print(f"  {t['metric']:44} {t['before']!s:>13} {t['after']!s:>14}  {t['limit']} {t['result']}")
    new = [a for a in fa_rows if a["classifier"] == after and not a["checked_by_eye"]]
    if new:
        print(f"\nFalse alarms of {after} that nobody has looked at yet ({len(new)}):")
        for a in new:
            print(f"  {a['image']} box {a['box_x']},{a['box_y']} {a['box_w']}x{a['box_h']}: {a['name']} "
                  f"{a['confidence']} {a['true_sign']}")
    failed = [t["metric"] for t in table if t["result"] == "FAIL"]
    print("\n" + (f"EXPECTATION FAILED: {', '.join(failed)}. Tell Member 1 before M3-12." if failed
                  else "All three expectations of the issue hold."))
    print(f"Results in {r}. DONE.")


# ---------------------------------------------------------------- main
def run_pairs(args, data: Path, split: str, frames, gt, detectors, classifiers):
    """Detections (cached per detector) and classifier outputs; yields (det, clf, cache)."""
    ex.MODELS = {name: path for name, (path, _) in classifiers.items()}
    for det, (path, det_md5) in detectors.items():
        ex.DETECTOR_WEIGHTS = path
        run_args = SimpleNamespace(data=data, det_thresholds=[T_DET], dummy=args.dummy, models=list(classifiers))
        print(f"\n== detector {det} ({path.name}) on {data.name} {split}: {len(frames)} frames", flush=True)
        cache = ex.cached_run(run_args, split, frames, det_md5, {c: m for c, (_, m) in classifiers.items()})
        for clf in classifiers:
            yield det, clf, cache


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.dummy:
        import tempfile
        tmp = Path(tempfile.mkdtemp(prefix="m3_blind_dummy_"))
        args.results, args.figures = tmp / "results", tmp / "figures"
        print(f"Dummy models: results go to {tmp}")
    detectors = find_weights({CURRENT[0]: DETECTORS[CURRENT[0]]} if args.final else DETECTORS, args.dummy)
    use = FINAL_CLASSIFIERS if args.final else M3_08_CLASSIFIERS
    classifiers = find_weights({name: CLASSIFIERS[name] for name in use}, args.dummy)
    names = {int(r["gtsrb_id"]): r["name"] for r in read_csv(ROOT / "common" / "class_map.csv")}
    frames, gt = load_extra(args.data, args.limit)
    review = {} if args.dummy else load_review()
    if args.final:
        final_run(args, frames, gt, detectors, classifiers, names, review)
        return
    det_rows, pipe_rows, fa_rows, unk_rows, picks = [], [], [], [], []
    for det, clf, cache in run_pairs(args, args.data, SPLIT, frames, gt, detectors, classifiers):
        md5s = (detectors[det][1], classifiers[clf][1])
        signs, outputs = ex.evaluate(frames, gt, cache, clf, T_DET, T_CLS)
        if clf == CURRENT[1]:  # detector recall does not depend on the classifier
            det_rows += detector_rows(det, md5s[0], signs)
        pipe_rows += pipeline_rows(det, clf, md5s, frames, signs, outputs, names)
        fa_rows += false_alarm_rows(det, clf, md5s, gt, outputs, names, review)
        unk_rows += unknown_rows(det, clf, md5s, signs, names)
        if (det, clf) == CURRENT:
            if review:
                alarms = [o for o in outputs if o["kind"] in ("background", "wrong class", "not in GTSRB")]
                correct = sum(verdict(review, o)[0] == CORRECT for o in alarms)
                unchecked = sum(not verdict(review, o)[0] for o in alarms)
                row = next(r for r in pipe_rows if (r["detector"], r["classifier"]) == CURRENT and r["group"] == "all"
                           and r["size"] == SIZES[0])
                row["note"] += (f"; checked by eye: {correct} of {len(alarms)} are real signs read correctly, "
                                f"{unchecked} not checked, {len(alarms) - correct} real failures = "
                                f"{(len(alarms) - correct) / len(frames):.4f} per image")
                print(row["note"])
            picks = failure_frames(args, frames, signs, outputs, gt, names, review)

    r = args.results
    ex.write_csv(r / "m3_blind_detector.csv", det_rows,
                 DETECTOR_COLUMNS)
    ex.write_csv(r / "m3_blind_pipeline.csv", pipe_rows,
                 PIPELINE_COLUMNS)
    ex.write_csv(r / "m3_blind_false_alarms.csv", fa_rows, list(fa_rows[0]) if fa_rows else ["detector"])
    ex.write_csv(r / "m3_blind_unknown_plates.csv", unk_rows, list(unk_rows[0]) if unk_rows else ["detector"])
    gaps = gap_rows(det_rows, pipe_rows, unk_rows)
    for g in gaps:
        g.update(detector_md5=detectors[g["detector"]][1],
                 classifier_md5=classifiers[g["classifier"]][1] if g["classifier"] else "")
    ex.write_csv(r / "m3_blind_gaps.csv", gaps, ["decides", "detector", "classifier", "gap", "group", "boxes",
                                                   "value", "rule", "detector_md5", "classifier_md5"])
    ex.write_csv(r / "m3_blind_failures.csv",
                 [{"detector": CURRENT[0], "classifier": CURRENT[1], **{k: p[k] for k in
                   ("failure", "image", "weather", "sign", "shape", "width", "distance", "text")},
                   "detector_md5": detectors[CURRENT[0]][1], "classifier_md5": classifiers[CURRENT[1]][1]}
                  for p in picks],
                 ["detector", "classifier", "failure", "image", "weather", "sign", "shape", "width", "distance", "text",
                  "detector_md5", "classifier_md5"])
    draw_failures(args, picks)

    if not args.no_reference:
        ref_frames, ref_gt = ex.load_split(args.reference_data, "val", args.limit)
        ref = {CURRENT[0]: detectors[CURRENT[0]]}
        refc = {CURRENT[1]: classifiers[CURRENT[1]]}
        for det, clf, cache in run_pairs(args, args.reference_data, "val", ref_frames, ref_gt, ref, refc):
            signs, outputs = ex.evaluate(ref_frames, ref_gt, cache, clf, T_DET, T_CLS)
            rows = ex.breakdown(ref_frames, signs, outputs)
            for row in rows:
                row.update(models=f"{det} + {clf}", split="carla_full val", det_threshold=T_DET, cls_threshold=T_CLS,
                           detector_md5=detectors[det][1], classifier_md5=classifiers[clf][1],
                           note="reference only: the round-1 detector chose its epoch on carla_full val, and "
                                "Town04, 05, 07 are in its training set")
            ex.write_csv(r / "m3_blind_reference.csv", rows, ex.RESULT_COLUMNS)

    print_summary(det_rows, pipe_rows, unk_rows, gaps)
    print(f"\nResults in {r}. DONE.")


def print_summary(det_rows, pipe_rows, unk_rows, gaps) -> None:
    print("\nHeadline (label boxes of 16 px or more), detection 0.10, classification 0.50:")
    print(f"  {'detector':9} {'classifier':11} {'recall':>7} {'cls acc':>8} {'end-to-end':>11} {'false al./img':>14}")
    for r in pipe_rows:
        if r["size"] == SIZES[0] and r["group_type"] == "all":
            print(f"  {r['detector']:9} {r['classifier']:11} {r['detector_recall']:>7} "
                  f"{r['classifier_accuracy_on_found']:>8} {r['end_to_end_rate']:>11} {r['false_alarms_per_image']:>14}")
    print("\nDetector recall, all label boxes (16 px or more / 8 to 15 px):")
    for r in det_rows:
        if r["group"] == "all signs":
            print(f"  {r['detector']:9} {r['size']:8} {r['detector_recall']} ({r['found']} of {r['label_boxes']})")
    print("\nSpeed limits 40 and 90 (16 px or more) read as a GTSRB class with confidence >= 0.50:")
    for r in unk_rows:
        if r["size"] == SIZES[0] and r["plates"].startswith("speed"):
            print(f"  {r['detector']:9} {r['classifier']:11} {r['read_as_gtsrb_conf_ge_050']} of {r['found']} found "
                  f"({r['share_of_found']})")
    print("\nGaps (decision rule of report/m3_blind_decision_rule.md):")
    for g in gaps:
        print(f"  [{g['decides']}] {g['detector']} {g['classifier']}: {g['gap']} {g['group']} {g['value']}")


if __name__ == "__main__":
    main()
