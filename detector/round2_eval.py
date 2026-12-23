"""Round 2 against round 1: the acceptance rule of M2-12, before and after.

Run from the repository root (GPU: a few minutes; CPU: about 20 minutes, a second run reuses the detections):

    python -m detector.round2_eval                    # round 1 against detector/weights/best_carla_r2.pt
    python -m detector.round2_eval --only-round1      # check: must give the round 1 numbers of the rule
    python -m detector.round2_eval --help

The rule is report/m2_round2_acceptance_rule.md, committed before the training. Both detectors are
measured in the same run with the same counting, at detection 0.10 and classification 0.50, with
best_carla.pt as classifier. CARLA is measured with the functions of M3-08 (carla_sim.experiments and
carla_sim.blind_eval), GTSDB with those of detector.carla_eval.

Untyped plates are neutral: a detection on one is neither a hit nor a false alarm. In carla_extra they
have type "untyped" in boxes.csv; in carla_full they are listed in detector/round2_untyped_review.csv.
extra_test (Town01) and carla_full test (Town15) are not opened.

Writes to report/results/:
    m2_carla_round2.csv               the six conditions, round 1 against round 2, passed or not
    m2_carla_round2_breakdown.csv     recall by size, shape, sign type, weather and distance
    m2_carla_round2_false_alarms.csv  every false alarm on extra_val, for a check by eye
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from types import SimpleNamespace

from carla_sim import blind_eval as be
from carla_sim import experiments as ex
from common.interface import CLASSIFICATION_THRESHOLD, DETECTION_THRESHOLD
from detector import carla_eval as ce
from detector.evaluate import class_names, load_ground_truth, match, weights_imgsz
from detector.prepare_round2 import REVIEW, box_of, read_csv

T_DET, T_CLS = DETECTION_THRESHOLD, CLASSIFICATION_THRESHOLD
ROUND1_MD5, CLASSIFIER_MD5 = be.DETECTORS["round1"][0], be.CLASSIFIERS["best_carla"][0]
RESULTS = Path("report/results")
BIG = be.SIZES[0]
EPS = 1e-9


def carla_run(name: str, weights: Path, classifier: Path, data: Path, split: str, frames, gt):
    """Signs and pipeline outputs of one detector, with the untyped plates marked as neutral."""
    ex.DETECTOR_WEIGHTS, ex.MODELS = weights, {"best_carla": classifier}
    args = SimpleNamespace(data=data, det_thresholds=[T_DET], dummy=False, models=["best_carla"])
    print(f"\n== {name} on {data.name} {split}: {len(frames)} frames", flush=True)
    cache = ex.cached_run(args, split, frames, ex.md5(weights), {"best_carla": ex.md5(classifier)})
    signs, outputs = ex.evaluate(frames, gt, cache, "best_carla", T_DET, T_CLS)
    for o in outputs:
        boxes = gt.get(o["image"], [])
        on_plate = boxes[o["gt"]]["type"] == "untyped" if o["gt"] >= 0 else \
            any(g["type"] == "untyped" and ex.iou(o["box"], g["box"]) >= ex.IOU_MATCH for g in boxes)
        o["alarm"] = o["kind"] != "correct"
        o["neutral"] = on_plate
    return signs, outputs


def found(signs: list[dict]) -> tuple[int, int]:
    return sum(s["found"] for s in signs), len(signs)


def measure(name: str, weights: Path, args, extra, full, gtsdb) -> dict:
    signs, outputs = carla_run(name, weights, args.classifier, args.extra, be.SPLIT, *extra)
    f_signs, _ = carla_run(name, weights, args.classifier, args.carla, "val", *full)
    typed = [s for s in signs if s["type"] != "untyped"]
    big = [s for s in typed if s["size"] == BIG]
    alarms = [o for o in outputs if o["alarm"]]
    g_images, g_gt = gtsdb
    print(f"\n== {name} on GTSDB val", flush=True)
    preds = ce.cached_predictions(f"r2eval_{ex.md5(weights)[:8]}", "gtsdb_val", weights, g_images,
                                  weights_imgsz(weights, 1280), True)
    g_pred, g_rec = match(g_gt, preds)
    g_at, _, _ = ce.operating_points(g_pred, len(g_rec), T_DET)
    return {"typed": typed, "untyped": [s for s in signs if s["type"] == "untyped"], "alarms": alarms,
            "full": f_signs, "gtsdb": g_at,
            "c1": found(big), "c2": found([s for s in big if s["shape"] == "rectangle"]),
            "c3": found([s for s in big if s["distance_bin"] == "20-30 m"]),
            "c4": found([s for s in f_signs if s["type"] != "untyped"]), "c5": (g_at["tp"], len(g_rec)),
            "c6": (sum(not o["neutral"] for o in alarms), len(extra[0])), "raw_alarms": len(alarms)}


CONDITIONS = [  # key, text, how round 2 is judged against round 1
    ("c1", "extra_val: recall, typed signs of 16 px or more", "above round 1", lambda a, b: b > a + EPS),
    ("c2", "extra_val: recall, rectangles of 16 px or more", "at least 0.90", lambda a, b: b >= 0.90 - EPS),
    ("c3", "extra_val: recall, typed signs of 16 px or more at 20 to 30 m", "above round 1", lambda a, b: b > a + EPS),
    ("c4", "carla_full val: recall, typed signs", "at most 0.01 below round 1", lambda a, b: b >= a - 0.01 - EPS),
    ("c5", "GTSDB val: recall, all signs", "at most 0.02 below round 1", lambda a, b: b >= a - 0.02 - EPS),
    ("c6", "extra_val: false alarms per image", "at most 0.02 above round 1", lambda a, b: b <= a + 0.02 + EPS)]


def breakdown(name: str, m: dict) -> list[dict]:
    rows = []

    def add(data, size, kind, group, sel):
        if sel:
            k, n = found(sel)
            rows.append({"detector": name, "data": data, "size": size, "group_type": kind, "group": group,
                         "signs": n, "found": k, "recall": round(k / n, 4)})
    for size in be.SIZES:
        sel = [s for s in m["typed"] if s["size"] == size]
        add("extra_val", size, "all", "typed signs", sel)
        add("extra_val", size, "all", "untyped plates (neutral)", [s for s in m["untyped"] if s["size"] == size])
        for kind, key, groups in (("shape", "shape", be.SHAPES), ("sign type", "type", be.TYPES),
                                  ("weather", "weather", ex.WEATHERS), ("distance", "distance_bin", be.DISTANCES)):
            for g in groups:
                add("extra_val", size, kind, g, [s for s in sel if s[key] == g])
        for g in ("30", "60", "90"):
            for shape in ("round", "rectangle"):
                add("extra_val", size, "type and shape", f"{g} {shape}",
                    [s for s in sel if s["type"] == g and s["shape"] == shape])
    full = [s for s in m["full"] if s["type"] != "untyped"]
    add("carla_full val", "all", "all", "typed signs", full)
    add("carla_full val", "all", "all", "untyped plates (neutral)", [s for s in m["full"] if s["type"] == "untyped"])
    for g in be.SHAPES:
        add("carla_full val", "all", "shape", g if g != "unknown" else "40 and 90", [s for s in full if s["shape"] == g])
    return rows


def main(argv: list[str] | None = None) -> None:
    data = Path(os.environ.get("DATA_ROOT", "./data"))
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--round1", type=Path, default=Path("detector/weights/best_carla_r1.pt"))
    p.add_argument("--round2", type=Path, default=Path("detector/weights/best_carla_r2.pt"))
    p.add_argument("--classifier", type=Path, default=Path("classifier/weights/best.pt"), help="best_carla.pt")
    p.add_argument("--carla", type=Path, default=data / "carla_full")
    p.add_argument("--extra", type=Path, default=data / "carla_extra")
    p.add_argument("--gtsdb", type=Path, default=data / "gtsdb_yolo")
    p.add_argument("--only-round1", action="store_true", help="measure round 1 only and write nothing")
    args = p.parse_args(argv)

    for path, want in ((args.round1, ROUND1_MD5), (args.classifier, CLASSIFIER_MD5)):
        if not path.exists() or ex.md5(path) != want:
            raise SystemExit(f"{path} is missing or is the wrong file (expected md5 {want}).")
    if not args.only_round1 and not args.round2.exists():
        raise SystemExit(f"{args.round2} not found.")

    extra = be.load_extra(args.extra, None)
    full = ex.load_split(args.carla, "val", None)
    plates = {(r["image"], box_of(r)) for r in read_csv(REVIEW) if r["dataset"] == "carla_full" and r["split"] == "val"}
    marked = 0
    for image, boxes in full[1].items():
        for g in boxes:
            x0, y0, x1, y1 = g["box"]
            g["type"] = "untyped" if (image, (x0, y0, x1 - x0, y1 - y0)) in plates else "typed"
            marked += g["type"] == "untyped"
    if marked != len(plates):
        raise SystemExit(f"Only {marked} of {len(plates)} reviewed plates were found in {args.carla}.")
    images = args.gtsdb / "images" / "val"
    gtsdb = (sorted(q for q in images.iterdir() if q.suffix.lower() in {".jpg", ".png"}),
             load_ground_truth(args.gtsdb / "boxes_gtsrb.csv"))

    models = {"round1": args.round1} if args.only_round1 else {"round1": args.round1, "round2": args.round2}
    got = {name: measure(name, w, args, extra, full, gtsdb) for name, w in models.items()}
    show = lambda m, k: f"{m[k][0]}/{m[k][1]} = {m[k][0] / m[k][1]:.4f}"
    one = got["round1"]
    if args.only_round1:
        print("\nRound 1 (the rule expects 418/432, 29/37, 132/146, GTSDB 345/361, 35 raw false alarms):")
        for key, text, _, _ in CONDITIONS:
            print(f"  {text:<64} {show(one, key)}")
        print(f"  false alarms with the counting of M3-08: {one['raw_alarms']}")
        return

    two, rows = got["round2"], []
    ids = {"round1_md5": ROUND1_MD5, "round2_md5": ex.md5(args.round2), "classifier_md5": CLASSIFIER_MD5}
    print(f"\n{'condition':<64} {'round 1':>18} {'round 2':>18}  passed")
    for i, (key, text, need, ok) in enumerate(CONDITIONS, 1):
        a, b = one[key][0] / one[key][1], two[key][0] / two[key][1]
        passed = ok(a, b)
        rows.append({"condition": i, "measure": text, "needed": need, "round1_count": one[key][0],
                     "round2_count": two[key][0], "out_of": one[key][1], "round1": round(a, 4), "round2": round(b, 4),
                     "passed": "yes" if passed else "no", **ids})
        print(f"{text:<64} {show(one, key):>18} {show(two, key):>18}  {'yes' if passed else 'NO'}")
    accepted = all(r["passed"] == "yes" for r in rows)
    n = len(extra[0])
    info = [("false alarms per image as counted in M3-08 (untyped plates included)", one["raw_alarms"], two["raw_alarms"], n),
            ("GTSDB val: false boxes at 0.10", one["gtsdb"]["fp"], two["gtsdb"]["fp"], len(gtsdb[0]))]
    for text, a, b, total in info:
        rows.append({"condition": "info", "measure": text, "needed": "", "round1_count": a, "round2_count": b,
                     "out_of": total, "round1": round(a / total, 4), "round2": round(b / total, 4), "passed": "", **ids})
        print(f"(info) {text}: {a} -> {b}")
    rows.append({"condition": "result", "measure": "all six conditions", "needed": "", "round1_count": "",
                 "round2_count": "", "out_of": "", "round1": "", "round2": "", "passed": "yes" if accepted else "no", **ids})
    print(f"\nRound 2 is {'ACCEPTED' if accepted else 'NOT accepted: round 1 stays'}.")

    names, alarms = class_names(), []
    for name, m in got.items():
        for o in sorted(m["alarms"], key=lambda o: -o["conf"]):
            x0, y0, x1, y1 = o["box"]
            alarms.append({"detector": name, "image": o["image"], "box_x": x0, "box_y": y0, "box_w": x1 - x0,
                           "box_h": y1 - y0, "score": round(o["score"], 4), "class": o["cls"],
                           "name": names.get(o["cls"], ""), "confidence": round(o["conf"], 4), "kind": o["kind"],
                           "neutral": int(o["neutral"])})
    ex.write_csv(RESULTS / "m2_carla_round2.csv", rows, list(rows[0]))
    b_rows = [r for name, m in got.items() for r in breakdown(name, m)]
    ex.write_csv(RESULTS / "m2_carla_round2_breakdown.csv", b_rows, list(b_rows[0]))
    ex.write_csv(RESULTS / "m2_carla_round2_false_alarms.csv", alarms,
                 list(alarms[0]) if alarms else ["detector"])
    print(f"Wrote {RESULTS}/m2_carla_round2.csv, _breakdown.csv and _false_alarms.csv")


if __name__ == "__main__":
    main()
