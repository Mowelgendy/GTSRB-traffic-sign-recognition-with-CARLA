"""Detector round 1 evaluation on CARLA val and GTSDB val (issue M2-07).

Run from the repository root (CPU is fine, a few minutes per model):

    python -m detector.carla_eval \\
        --weights detector/weights/best_n1280.pt detector/weights/r1_carla.pt detector/weights/r1_mixed.pt \\
        --names baseline r1_carla r1_mixed
    python -m detector.carla_eval --reuse ...        # reuse saved predictions
    python -m detector.carla_eval --help

The first model is the baseline (best_n1280.pt, the M2-04 detector). For every model:
- CARLA val (300 frames, 285 sign boxes from data/carla_full/boxes.csv): precision, recall,
  F1 and AP50 at the detection threshold (0.10, from common/interface.py) and at the
  best-F1 score threshold; recall by shape (round, rectangle, octagon, triangle, unknown =
  speed limit 40/90 or untyped plate), by weather and by distance (5-10, 10-20, 20-30,
  over 30 m; unknown for the signs without a GTSRB class).
- GTSDB val (300 images, 361 signs): precision, recall, AP50 at 0.10 and at the best F1,
  to check that the detector does not forget real photos.
- Speed: median ms per frame for the detector on this device (30 CARLA val frames, batch 1).
Then it chooses: among the fine-tuned models whose GTSDB recall at 0.10 is at most 0.02
below the baseline, the one with the highest CARLA val recall at 0.10 (ties: AP50). For the
chosen model it draws 12 failure frames (6 missed signs at random with seed 42, the 6 most
confident false boxes), with shape and weather.

Matching as in detector/evaluate.py: IoU >= 0.5, highest score first. CARLA test is not
opened. AP50 is the own 101-point computation (close to ultralytics' mAP50).

Writes report/results/m2_carla_round1.csv, m2_carla_round1_breakdown.csv,
m2_carla_round1_failures.csv, m2_carla_round1_speed.csv and
report/figures/m2_carla_round1.png, m2_carla_round1_failures.png.
Predictions are cached in detector/runs/carla_eval/ (git-ignored).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import statistics
import time
from pathlib import Path

import numpy as np

from common.interface import DETECTION_THRESHOLD
from detector.evaluate import load_ground_truth, match, pr_curve, predict_all, weights_imgsz

SEED = 42
RESULTS = Path("report/results")
FIGURES = Path("report/figures")
CACHE_DIR = Path("detector/runs/carla_eval")
SHAPES = ["round", "rectangle", "octagon", "triangle", "unknown"]
WEATHERS = ["clear", "cloudy", "rain", "dusk", "night"]
DISTANCES = ["5-10 m", "10-20 m", "20-30 m", "over 30 m", "unknown"]


def carla_val(carla: Path):
    """Images of the val split and ground truth with shape, weather, distance per box."""
    with open(carla / "frames.csv", newline="") as f:
        frames = [r for r in csv.DictReader(f) if r["split"] == "val"]
    boxes_csv = carla / "boxes.csv"
    if not boxes_csv.exists():
        raise SystemExit(f"{boxes_csv} not found. Run python -m carla_sim.dataset_report once.")
    gt: dict[str, list[dict]] = {}
    with open(boxes_csv, newline="") as f:
        for r in csv.DictReader(f):
            if r["split"] != "val":
                continue
            x, y, w, h = (float(r[k]) for k in ("box_x", "box_y", "box_w", "box_h"))
            name = Path(r["image"]).name
            gt.setdefault(name, []).append({
                "cls": int(r["class_id"]) if r["class_id"] else -1, "box": (x, y, x + w, y + h),
                "shape": r["shape"] or "unknown", "weather": r["weather"],
                "distance": r["distance_bin"] or "unknown", "group": r["group"]})
    images = [carla / fr["image"] for fr in frames]
    return images, gt


def cached_predictions(tag: str, dataset: str, weights: Path, images: list[Path], imgsz: int, reuse: bool):
    path = CACHE_DIR / f"{tag}_{dataset}.json"
    key = f"{weights.resolve()}|{weights.stat().st_size}|{imgsz}|{len(images)}"
    if reuse and path.exists():
        c = json.loads(path.read_text())
        if c.get("key") == key:
            print(f"  reusing {path}")
            return c["preds"]
    print(f"  predicting {len(images)} {dataset} images with {weights} at {imgsz}...", flush=True)
    preds = predict_all(weights, images, imgsz)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"key": key, "preds": preds}))
    return preds


def operating_points(pred_recs, n_gt, threshold):
    precision, recall, scores, ap = pr_curve(pred_recs, n_gt)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9) if len(precision) else np.zeros(1)
    k = int(np.argmax(f1)) if len(f1) else 0
    best_thr = float(scores[k]) if len(scores) else 1.0

    def at(t):
        tp = sum(r["tp"] and r["score"] >= t for r in pred_recs)
        fp = sum((not r["tp"]) and r["score"] >= t for r in pred_recs)
        p, rr = tp / max(tp + fp, 1), tp / max(n_gt, 1)
        return {"threshold": round(t, 4), "tp": tp, "fp": fp, "fn": n_gt - tp, "precision": round(p, 4),
                "recall": round(rr, 4), "f1": round(2 * p * rr / max(p + rr, 1e-9), 4)}
    return at(threshold), at(best_thr), ap


def measure_speed(weights: Path, images: list[Path], imgsz: int, n: int = 30) -> float:
    import cv2
    import torch
    from ultralytics import YOLO
    model = YOLO(str(weights))
    device = 0 if torch.cuda.is_available() else "cpu"
    times = []
    for i, p in enumerate(images[:n + 3]):
        img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
        t0 = time.perf_counter()
        model.predict(img, imgsz=imgsz, conf=DETECTION_THRESHOLD, device=device, verbose=False)
        if i >= 3:
            times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times)


def draw_breakdown(rows: list[dict], names: list[str], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(18, 4.8), gridspec_kw={"width_ratios": [5, 5, 5]})
    colors = ["#9D9D9D", "#4C78A8", "#54A24B", "#E45756", "#B279A2"]
    for ax, (kind, groups, title) in zip(axes, [("shape", SHAPES, "by shape"),
                                                ("weather", WEATHERS, "by weather"),
                                                ("distance", DISTANCES, "by distance")]):
        groups = [g for g in groups if any(r["kind"] == kind and r["group"] == g for r in rows)]
        x = np.arange(len(groups))
        width = 0.8 / max(len(names), 1)
        for i, nm in enumerate(names):
            vals, labels = [], []
            for g in groups:
                r = next((r for r in rows if r["model"] == nm and r["kind"] == kind and r["group"] == g), None)
                vals.append(r["recall_at_thr"] if r else 0)
                labels.append(f"{r['found_at_thr']}/{r['n']}" if r else "")
            bars = ax.bar(x + (i - (len(names) - 1) / 2) * width, vals, width, label=nm, color=colors[i % 5])
            for b, lab in zip(bars, labels):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, lab, ha="center",
                        fontsize=6, rotation=90)
        ax.set_xticks(x, groups, rotation=15)
        ax.set_ylim(0, 1.18)
        ax.set_title(f"CARLA val recall at {DETECTION_THRESHOLD:.2f}, {title}", fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)


def draw_failures(items: list[dict], out: Path, title: str) -> None:
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 6, figsize=(18, 6.4))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, it in zip(axes.ravel(), items):
        bgr = cv2.imdecode(np.fromfile(str(it["path"]), np.uint8), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        x0, y0, x1, y1 = it["box"]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        half = max(60, 3 * max(x1 - x0, y1 - y0))
        X0, Y0, X1, Y1 = int(max(0, cx - half)), int(max(0, cy - half)), int(min(w, cx + half)), int(min(h, cy + half))
        crop = rgb[Y0:Y1, X0:X1].copy()
        col = (255, 200, 0) if it["kind"] == "missed" else (255, 0, 0)
        cv2.rectangle(crop, (int(x0 - X0), int(y0 - Y0)), (int(x1 - X0), int(y1 - Y0)), col, 2)
        ax.imshow(crop)
        ax.set_title(f"{it['id']} {it['kind']}: {it['detail']}", fontsize=7.5)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    data_root = Path(os.environ.get("DATA_ROOT", "./data"))
    p = argparse.ArgumentParser(description="Evaluate detector weights on CARLA val (by shape, weather, "
                                "distance) and GTSDB val, choose round-1 weights, draw failures. Repo root.")
    p.add_argument("--weights", type=Path, nargs="+", required=True, help="first = baseline")
    p.add_argument("--names", nargs="+", default=None, help="short names (default: file stems)")
    p.add_argument("--carla", type=Path, default=data_root / "carla_full")
    p.add_argument("--gtsdb", type=Path, default=data_root / "gtsdb_yolo")
    p.add_argument("--threshold", type=float, default=DETECTION_THRESHOLD)
    p.add_argument("--max-gtsdb-drop", type=float, default=0.02)
    p.add_argument("--reuse", action="store_true")
    p.add_argument("--no-speed", action="store_true")
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args(argv)

    names = args.names or [w.stem for w in args.weights]
    if len(names) != len(args.weights):
        raise SystemExit("--names must have one name per --weights")
    for w in args.weights:
        if not w.exists():
            raise SystemExit(f"{w} not found")
    random.seed(args.seed)
    np.random.seed(args.seed)
    t = args.threshold
    c_images, c_gt = carla_val(args.carla)
    g_gt = load_ground_truth(args.gtsdb / "boxes_gtsrb.csv")
    g_images = sorted(q for q in (args.gtsdb / "images" / "val").iterdir() if q.suffix.lower() in {".jpg", ".png"})
    n_c = sum(len(v) for v in c_gt.values())
    print(f"CARLA val: {len(c_images)} frames, {n_c} sign boxes; GTSDB val: {len(g_images)} images; threshold {t}")

    summary, breakdown, speed, state = [], [], [], {}
    for w, nm in zip(args.weights, names):
        imgsz = weights_imgsz(w, 1280)
        print(f"\n{nm}: {w} (imgsz {imgsz})")
        cp = cached_predictions(nm, "carla_val", w, c_images, imgsz, args.reuse)
        gp = cached_predictions(nm, "gtsdb_val", w, g_images, imgsz, args.reuse)
        c_pred, c_rec = match(c_gt, cp)
        g_pred, g_rec = match(g_gt, gp)
        c_at, c_best, c_ap = operating_points(c_pred, len(c_rec), t)
        g_at, g_best, g_ap = operating_points(g_pred, len(g_rec), t)
        for ds, at, best, ap in (("carla_val", c_at, c_best, c_ap), ("gtsdb_val", g_at, g_best, g_ap)):
            for label, op in ((f"threshold {t:.2f}", at), ("best F1", best)):
                summary.append({"model": nm, "weights": w.as_posix(), "test_set": ds, "operating_point": label,
                                **op, "AP50": round(ap, 4)})
        # breakdown by shape / weather / distance on CARLA val
        attrs = {(img, j): gi for img, lst in c_gt.items() for j, gi in enumerate(lst)}
        for kind, groups in (("shape", SHAPES), ("weather", WEATHERS), ("distance", DISTANCES)):
            for g in groups:
                sel = [r for r in c_rec if attrs[(r["image"], r["index"])][kind] == g]
                if not sel:
                    continue
                k_t = sum(r["matched_score"] >= t for r in sel)
                k_b = sum(r["matched_score"] >= c_best["threshold"] for r in sel)
                breakdown.append({"model": nm, "kind": kind, "group": g, "n": len(sel), "found_at_thr": k_t,
                                  "recall_at_thr": round(k_t / len(sel), 4), "found_at_best_f1": k_b,
                                  "recall_at_best_f1": round(k_b / len(sel), 4),
                                  "best_f1_threshold": c_best["threshold"]})
        state[nm] = {"c_pred": c_pred, "c_rec": c_rec, "attrs": attrs, "weights": w}
        print(f"  CARLA val @ {t:.2f}: P {c_at['precision']:.3f} R {c_at['recall']:.3f} F1 {c_at['f1']:.3f} "
              f"AP50 {c_ap:.3f} | best F1 at {c_best['threshold']:.2f}: P {c_best['precision']:.3f} "
              f"R {c_best['recall']:.3f}")
        print(f"  GTSDB val @ {t:.2f}: P {g_at['precision']:.3f} R {g_at['recall']:.3f} AP50 {g_ap:.3f} | "
              f"best F1: P {g_best['precision']:.3f} R {g_best['recall']:.3f}")
        rect = next((b for b in breakdown if b["model"] == nm and b["kind"] == "shape" and b["group"] == "rectangle"), None)
        if rect:
            print(f"  rectangles @ {t:.2f}: {rect['found_at_thr']}/{rect['n']}")
        if not args.no_speed:
            ms = measure_speed(w, c_images, imgsz)
            import platform
            import torch
            dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else \
                f"CPU ({platform.processor() or platform.machine()}, {os.cpu_count()} threads)"
            speed.append({"model": nm, "device": dev, "imgsz": imgsz, "detect_ms_median": round(ms, 1)})
            print(f"  speed: detect {ms:.1f} ms per frame on {dev}")

    # choose
    base = names[0]
    base_g = next(s for s in summary if s["model"] == base and s["test_set"] == "gtsdb_val" and s["operating_point"].startswith("threshold"))
    cands = []
    for nm in names[1:]:
        g = next(s for s in summary if s["model"] == nm and s["test_set"] == "gtsdb_val" and s["operating_point"].startswith("threshold"))
        c = next(s for s in summary if s["model"] == nm and s["test_set"] == "carla_val" and s["operating_point"].startswith("threshold"))
        ok = g["recall"] >= base_g["recall"] - args.max_gtsdb_drop
        cands.append((ok, c["recall"], c["AP50"], nm, g["recall"]))
        print(f"\n{nm}: GTSDB recall {g['recall']:.3f} vs baseline {base_g['recall']:.3f} "
              f"({'ok' if ok else 'drops more than ' + str(args.max_gtsdb_drop)}); CARLA val recall {c['recall']:.3f}")
    chosen = None
    eligible = [c for c in cands if c[0]]
    if eligible:
        chosen = max(eligible, key=lambda c: (c[1], c[2]))[3]
        print(f"\nChosen: {chosen} (highest CARLA val recall at {t:.2f} among models within "
              f"{args.max_gtsdb_drop} GTSDB recall of the baseline)")
    elif cands:
        print("\nNo fine-tuned model keeps GTSDB recall within the limit; none chosen.")

    # failures of the chosen model (or the last model)
    fail_model = chosen or names[-1]
    st = state[fail_model]
    rng = random.Random(args.seed)
    missed = [r for r in st["c_rec"] if r["matched_score"] < t]
    pick = rng.sample(missed, min(6, len(missed)))
    false = sorted([r for r in st["c_pred"] if not r["tp"] and r["score"] >= t], key=lambda r: -r["score"])[:6]
    items, frows = [], []
    by_name = {q.name: q for q in c_images}
    weather_of = {}
    with open(args.carla / "frames.csv", newline="") as f:
        for r in csv.DictReader(f):
            weather_of[Path(r["image"]).name] = r["weather"]
    for i, r in enumerate(pick, 1):
        a = st["attrs"][(r["image"], r["index"])]
        x0, y0, x1, y1 = r["box"]
        d = f"{a['shape']}, {a['weather']}, {a['distance']}, {x1 - x0:.0f} px, best score {r['best_score']:.2f}"
        items.append({"id": f"M{i}", "kind": "missed", "path": by_name[r["image"]], "box": r["box"], "detail": d})
        frows.append({"id": f"M{i}", "kind": "missed", "image": r["image"], "box": [round(v) for v in r["box"]],
                      "shape": a["shape"], "weather": a["weather"], "distance": a["distance"],
                      "score": round(r["best_score"], 3)})
    for i, r in enumerate(false, 1):
        x0, y0, x1, y1 = r["box"]
        wt = weather_of.get(r["image"], "?")
        d = f"{wt}, score {r['score']:.2f}, {x1 - x0:.0f} px, IoU w/ sign {r['max_iou']:.2f}"
        items.append({"id": f"F{i}", "kind": "false box", "path": by_name[r["image"]], "box": r["box"], "detail": d})
        frows.append({"id": f"F{i}", "kind": "false box", "image": r["image"], "box": [round(v) for v in r["box"]],
                      "shape": "", "weather": wt, "distance": "", "score": round(r["score"], 3)})

    RESULTS.mkdir(parents=True, exist_ok=True)

    def write(path, rows):
        if rows:
            with open(path, "w", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=list(rows[0]))
                wr.writeheader()
                wr.writerows(rows)
    write(RESULTS / "m2_carla_round1.csv", [{**s, "chosen": s["model"] == chosen} for s in summary])
    write(RESULTS / "m2_carla_round1_breakdown.csv", breakdown)
    write(RESULTS / "m2_carla_round1_failures.csv", frows)
    write(RESULTS / "m2_carla_round1_speed.csv", speed)
    draw_breakdown(breakdown, names, FIGURES / "m2_carla_round1.png")
    if items:
        draw_failures(items, FIGURES / "m2_carla_round1_failures.png",
                      f"CARLA val, {fail_model}: 6 missed signs (yellow, random, seed 42) and the 6 most "
                      f"confident false boxes (red) at threshold {t:.2f}")
    print(f"\nWrote {RESULTS}/m2_carla_round1*.csv and {FIGURES}/m2_carla_round1*.png")


if __name__ == "__main__":
    main()
