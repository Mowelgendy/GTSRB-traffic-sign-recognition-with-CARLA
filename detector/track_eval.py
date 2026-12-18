"""Simulated drives to test the tracker with real classifier outputs on CARLA crops (M2-08).

Run from the repository root (CPU, a minute or two):

    python -m detector.track_eval                         # choose N on val, report test once
    python -m detector.track_eval --carla data/carla_full --drives 500
    python -m detector.track_eval --help

What it does
1. Runs the final classifier (classifier/weights/best.pt) once on every CARLA crop in
   <carla>/crops_index.csv and caches (class, confidence) per crop.
2. Builds simulated drives from those real outputs. In a drive, a sign (sometimes two) comes
   closer from about 30 m to 6 m, --step m per frame (default 1 m: 36 km/h at 10 fps). In each frame:
   - the detector misses the sign with probability --p-miss (default 0.10);
   - otherwise the classifier output is the real output on a random crop of the same class
     and split, taken among the --k-near crops closest to the current distance;
   - run_pipeline drops outputs below the classification threshold, so those frames look
     like misses to the tracker;
   - the box comes from a pinhole camera (1280 x 720, 90 degree field of view, sign 0.75 m
     wide, 3 to 5 m to the side), so it grows and moves outward as the car gets closer.
3. Feeds the frames to Tracker and scores, per window size N:
   - single-frame accuracy: share of pipeline outputs (confidence >= threshold) with the
     right class; voted accuracy: share of the same outputs where the track's voted class
     is right (same frames, so the two compare directly);
   - signs announced, signs whose first announcement is right, wrong announcements
     (announcements with the wrong class, including re-announcements and duplicates),
     duplicate announcements (a second track on the same sign) and frames to announce
     (from the first frame the sign is in view to its first announcement).
4. Runs every window N at every classification threshold on the tuning splits (default
   train+val, with the GTSRB-only classifier, see below). Both classifiers give their wrong
   answers with confidence below 0.50, so at 0.50 every output is right and voting has
   nothing to fix; N is therefore chosen at the lowest threshold, where wrong classes pass.
   This also answers the threshold question:
   with voting, can the classification threshold go from 0.50 to 0.40 or 0.30 without more
   wrong announcements? Then reports the chosen setting once on the test split.
5. Measures the tracker's time per frame.

Rules from the issue: the CARLA test crops are never used to choose anything. The final
classifier (best_carla) was fine-tuned on the CARLA train crops and its epoch was picked on
val, so it is near-perfect there (99.6% on val) and every window N looks the same. The
settings are therefore chosen with the GTSRB-only classifier (best_gtsrb.pt) on the
train+val crops: real outputs on real CARLA crops, but noisy, which is the situation voting
is for. The test split is then reported once with the final classifier.

Writes report/results/m2_tracker.csv, report/results/m2_tracker_speed.csv and
report/figures/m2_tracker.png. Cache: detector/runs/tracker/crop_outputs.json (git-ignored).
"""
from __future__ import annotations

import argparse
import bisect
import csv
import json
import os
import random
import statistics
import time
from pathlib import Path

import numpy as np

from common.interface import Box, Detection
from detector.track import Tracker

SEED = 42
W_IMG, H_IMG, FOCAL = 1280, 720, 640.0      # 90 degree horizontal field of view
SIGN_W, SIGN_UP = 0.75, 0.8                  # sign width (m), sign centre above the camera (m)
STEP_M = 1.0                                 # metres per frame (set by --step)
RESULTS = Path("report/results")
FIGURES = Path("report/figures")
CACHE = Path("detector/runs/tracker/crop_outputs.json")


# ---------------------------------------------------------------- classifier outputs on crops

def load_crops(carla: Path) -> list[dict]:
    with open(carla / "crops_index.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["split"] = r["image"].replace("\\", "/").split("/")[1]
        r["class_id"] = int(r["class_id"])
        r["distance_m"] = float(r["distance_m"])
    return rows


def classify_crops(carla: Path, rows: list[dict], weights: Path) -> dict[str, tuple[int, float]]:
    """(class, confidence) of `weights` on every crop, cached per weights file."""
    key = f"{carla.resolve()}|{weights.resolve()}|{weights.stat().st_size}"
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    if key in cache and len(cache[key]) == len(rows):
        print(f"Reusing outputs of {weights} from {CACHE}")
        return {k: tuple(v) for k, v in cache[key].items()}
    import cv2
    from classifier import infer
    infer.WEIGHTS_PATH = weights
    infer._model = None
    crops = []
    for r in rows:
        bgr = cv2.imdecode(np.fromfile(str(carla / r["crop_path"]), np.uint8), cv2.IMREAD_COLOR)
        crops.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    print(f"Classifying {len(crops)} CARLA crops with {weights}...")
    res = infer.classify_batch(crops)
    out = {r["crop_path"]: (int(c), float(p)) for r, (c, p) in zip(rows, res)}
    cache[key] = out
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(cache))
    return out


class Pool:
    """Real classifier outputs for one split, by class, sorted by distance."""

    def __init__(self, rows: list[dict], outputs: dict, splits: list[str], min_crops: int = 3):
        self.by_class: dict[int, list[tuple[float, int, float]]] = {}
        for r in rows:
            if r["split"] in splits:
                c, p = outputs[r["crop_path"]]
                self.by_class.setdefault(r["class_id"], []).append((r["distance_m"], c, p))
        self.by_class = {k: sorted(v) for k, v in self.by_class.items() if len(v) >= min_crops}
        self.classes = sorted(self.by_class)

    def sample(self, cls: int, dist: float, k: int, rng: random.Random) -> tuple[int, float]:
        lst = self.by_class[cls]
        i = bisect.bisect_left(lst, (dist, -1, -1.0))
        lo, hi = max(0, i - k), min(len(lst), i + k)
        near = sorted(lst[lo:hi], key=lambda q: abs(q[0] - dist))[:k]
        _, c, p = rng.choice(near)
        return c, p


# ---------------------------------------------------------------- simulated drives

def make_drive(pool: Pool, rng: random.Random, p_two: float) -> list[dict]:
    """Signs of one drive: class, side, lateral offset, start frame, distances per frame."""
    n = 2 if (rng.random() < p_two and len(pool.classes) > 1) else 1
    classes = rng.sample(pool.classes, n)
    side = rng.choice([-1, 1])
    signs = []
    for i, c in enumerate(classes):
        d0, d1 = rng.uniform(28, 32), rng.uniform(6, 8)
        steps = int((d0 - d1) / STEP_M) + 1
        signs.append({"sign": i, "cls": c, "lateral": (side if i == 0 else -side) * rng.uniform(3, 5),
                      "start": 0 if i == 0 else rng.randint(0, 8),
                      "dists": [d0 - k * STEP_M for k in range(steps)]})
    return signs


def box_at(sign: dict, dist: float, rng: random.Random) -> Box:
    s = FOCAL * SIGN_W / dist
    cx = W_IMG / 2 + FOCAL * sign["lateral"] / dist + rng.uniform(-1, 1)
    cy = H_IMG / 2 - FOCAL * SIGN_UP / dist + rng.uniform(-1, 1)
    s = max(8.0, s * rng.uniform(0.95, 1.05))
    return Box(int(cx - s / 2), int(cy - s / 2), int(s), int(s), 0.8)


def simulate(pool: Pool, n_drives: int, window: int, cls_thr: float, args, seed: int,
             timing: list | None = None) -> dict:
    rng = random.Random(seed)
    st = {"outputs": 0, "single_ok": 0, "voted_ok": 0, "signs": 0, "announced": 0,
          "first_right": 0, "final_right": 0, "wrong_ann": 0, "dup_ann": 0, "ann_total": 0,
          "frames_to_announce": []}
    for _ in range(n_drives):
        signs = make_drive(pool, rng, args.p_two)
        n_frames = max(s["start"] + len(s["dists"]) for s in signs)
        tr = Tracker(iou_threshold=args.iou, max_missed=args.max_missed, window=window,
                     min_hits=args.min_hits, switch_ratio=args.switch_ratio)
        track_sign: dict[int, dict[int, int]] = {}      # track id -> {sign: count}
        sign_anns: dict[int, list] = {s["sign"]: [] for s in signs}
        for f in range(n_frames):
            dets, who = [], []
            for s in signs:
                k = f - s["start"]
                if not 0 <= k < len(s["dists"]):
                    continue
                if rng.random() < args.p_miss:
                    continue
                c, p = pool.sample(s["cls"], s["dists"][k], args.k_near, rng)
                if p < cls_thr:          # run_pipeline would drop it
                    continue
                dets.append(Detection(box_at(s, s["dists"][k], rng), c, p))
                who.append(s)
            order = list(range(len(dets)))
            rng.shuffle(order)
            dets, who = [dets[i] for i in order], [who[i] for i in order]
            t0 = time.perf_counter()
            out = tr.update(dets)
            if timing is not None:
                timing.append((time.perf_counter() - t0) * 1e6)
            voted = {t.track_id: t.class_id for t in out.tracks}
            for di, s in enumerate(who):
                tid = out.assignments[di]
                track_sign.setdefault(tid, {}).setdefault(s["sign"], 0)
                track_sign[tid][s["sign"]] += 1
                st["outputs"] += 1
                st["single_ok"] += dets[di].class_id == s["cls"]
                st["voted_ok"] += voted.get(tid) == s["cls"]
            for a in out.announcements:
                counts = track_sign.get(a.track_id, {})
                if not counts:
                    continue
                sid = max(counts, key=counts.get)
                sign_anns[sid].append((a.frame, a.class_id, a.track_id, a.kind))
        for s in signs:
            st["signs"] += 1
            anns = sign_anns[s["sign"]]
            st["ann_total"] += len(anns)
            st["wrong_ann"] += sum(c != s["cls"] for _, c, _, _ in anns)
            st["dup_ann"] += max(0, len({tid for _, _, tid, _ in anns}) - 1)
            if anns:
                st["announced"] += 1
                st["first_right"] += anns[0][1] == s["cls"]
                st["final_right"] += anns[-1][1] == s["cls"]
                st["frames_to_announce"].append(anns[0][0] - s["start"])
    n = max(st["signs"], 1)
    fta = st["frames_to_announce"]
    return {
        "window": window, "cls_threshold": cls_thr, "drives": n_drives, "signs": st["signs"],
        "pipeline_outputs": st["outputs"],
        "single_frame_acc": round(st["single_ok"] / max(st["outputs"], 1), 4),
        "voted_acc": round(st["voted_ok"] / max(st["outputs"], 1), 4),
        "signs_announced": round(st["announced"] / n, 4),
        "first_announcement_right": round(st["first_right"] / n, 4),
        "final_announcement_right": round(st["final_right"] / n, 4),
        "wrong_announcements": st["wrong_ann"],
        "wrong_per_100_signs": round(100 * st["wrong_ann"] / n, 2),
        "duplicate_announcements": st["dup_ann"],
        "announcements_per_sign": round(st["ann_total"] / n, 3),
        "frames_to_announce_median": statistics.median(fta) if fta else "",
        "frames_to_announce_mean": round(statistics.mean(fta), 2) if fta else "",
    }


# ---------------------------------------------------------------- figure

def draw(grid: list[dict], fig_path: Path, tune: str, chosen: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {0.30: "#E45756", 0.40: "#F58518", 0.50: "#4C78A8"}
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.5))
    for t in sorted({r["cls_threshold"] for r in grid}):
        sel = sorted([r for r in grid if r["cls_threshold"] == t], key=lambda r: r["window"])
        ns = [r["window"] for r in sel]
        col = colors.get(round(t, 2), "gray")
        axes[0].plot(ns, [r["single_frame_acc"] for r in sel], ":", color=col)
        axes[0].plot(ns, [r["voted_acc"] for r in sel], "o-", color=col, label=f"cls {t:.2f}")
        axes[1].plot(ns, [r["wrong_per_100_signs"] for r in sel], "o-", color=col, label=f"cls {t:.2f}")
        axes[2].plot(ns, [100 * r["first_announcement_right"] for r in sel], "o-", color=col, label=f"cls {t:.2f}")
        axes[3].plot(ns, [r["frames_to_announce_mean"] for r in sel], "o-", color=col, label=f"cls {t:.2f}")
    axes[0].set_title("voted (solid) vs single-frame (dotted) accuracy", fontsize=10)
    axes[1].set_title("wrong announcements per 100 signs", fontsize=10)
    axes[2].set_title("% of signs announced right the first time", fontsize=10)
    axes[3].set_title("frames to announce (mean)", fontsize=10)
    for a in axes:
        a.set_xlabel("window N (frames)")
        a.grid(alpha=0.3)
        a.axvline(chosen, color="gray", ls="--", lw=1)
        a.legend(fontsize=8)
    fig.suptitle(f"Tracker on simulated drives with real classifier outputs ({tune}); "
                 f"dashed line: chosen N = {chosen}", fontsize=11)
    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> None:
    data_root = Path(os.environ.get("DATA_ROOT", "./data"))
    default_carla = data_root / "carla_full" if (data_root / "carla_full").exists() else data_root / "carla"
    p = argparse.ArgumentParser(description="Simulated drives with real classifier outputs on CARLA crops, "
                                "to choose and test the tracker settings. Run from the repo root.")
    p.add_argument("--carla", type=Path, default=default_carla,
                   help=f"CARLA dataset folder with crops_index.csv (default: {default_carla})")
    p.add_argument("--classifier", type=Path, default=Path("classifier/weights/best.pt"),
                   help="final classifier, used for the test report (default: classifier/weights/best.pt)")
    p.add_argument("--tune-classifier", type=Path, default=Path("classifier/weights/best_gtsrb.pt"),
                   help="classifier whose outputs on the tuning crops choose the settings (default: the "
                        "GTSRB-only best_gtsrb.pt, which is noisy on CARLA; the final one is near-perfect "
                        "on train/val because it was fine-tuned on them)")
    p.add_argument("--tune-splits", nargs="+", default=["train", "val"],
                   help="splits used to choose N (default: train val; never the test split)")
    p.add_argument("--test-split", default="test")
    p.add_argument("--windows", type=int, nargs="+", default=[1, 3, 5, 7, 9, 11])
    p.add_argument("--cls-thresholds", type=float, nargs="+", default=[0.30, 0.40, 0.50])
    p.add_argument("--cls-threshold", type=float, default=0.50, help="threshold for the window table")
    p.add_argument("--drives", type=int, default=500)
    p.add_argument("--step", type=float, default=1.0,
                   help="metres driven per frame (default 1.0: 36 km/h at 10 frames per second)")
    p.add_argument("--p-miss", type=float, default=0.10)
    p.add_argument("--p-two", type=float, default=0.30, help="share of drives with two signs")
    p.add_argument("--k-near", type=int, default=5)
    p.add_argument("--iou", type=float, default=0.3)
    p.add_argument("--max-missed", type=int, default=5)
    p.add_argument("--min-hits", type=int, default=3)
    p.add_argument("--switch-ratio", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    globals()["STEP_M"] = args.step
    if args.test_split in args.tune_splits:
        raise SystemExit("The test split must not be used for tuning.")
    rows = load_crops(args.carla)
    outputs = classify_crops(args.carla, rows, args.classifier)
    tune_out = outputs if args.tune_classifier == args.classifier else \
        classify_crops(args.carla, rows, args.tune_classifier)
    tune = Pool(rows, tune_out, args.tune_splits)
    test = Pool(rows, outputs, [args.test_split])
    tune_name = "+".join(args.tune_splits)
    print(f"Tuning outputs: {args.tune_classifier} on {tune_name}; test outputs: {args.classifier} "
          f"on {args.test_split}")
    print(f"CARLA {args.carla}: {len(rows)} crops; tuning on {tune_name} "
          f"(classes {tune.classes}), test on {args.test_split} (classes {test.classes})")
    for name, pl in ((tune_name, tune), (args.test_split, test)):
        allc = [q for v in pl.by_class.items() for q in [(v[0], x) for x in v[1]]]
        acc = sum(c == k for k, (_, c, _) in allc) / max(len(allc), 1)
        print(f"  {name}: {len(allc)} crops, single-crop accuracy {acc:.3f}")

    # window x threshold grid on the tuning splits
    timing: list[float] = []
    grid = []
    for t in sorted(args.cls_thresholds):
        for n in args.windows:
            r = simulate(tune, args.drives, n, t, args, args.seed, timing if t == max(args.cls_thresholds) else None)
            r["split"] = tune_name
            r["kind"] = "grid"
            grid.append(r)
    # Below 0.50 wrong classes pass the threshold, so that is where the window matters.
    # Choose N at the lowest threshold: fewest wrong announcements, then most right first
    # announcements, then fastest; ties go to the smaller window.
    low = min(args.cls_thresholds)
    cand = [r for r in grid if r["cls_threshold"] == low]
    best = min(cand, key=lambda r: (r["wrong_announcements"], -r["first_announcement_right"],
                                    r["frames_to_announce_mean"], r["window"]))
    chosen = best["window"]
    win_rows = [r for r in grid if r["cls_threshold"] == args.cls_threshold]
    thr_rows = [r for r in grid if r["window"] == chosen]
    # for information: the final classifier on the tuning crops (near-perfect there)
    info_rows = []
    if args.tune_classifier != args.classifier:
        final_tune = Pool(rows, outputs, args.tune_splits)
        for t in sorted(args.cls_thresholds):
            r = simulate(final_tune, args.drives, chosen, t, args, args.seed)
            r["split"] = tune_name
            r["kind"] = "final clf (info)"
            info_rows.append(r)
    # report on test, once: no voting (N = 1) against the chosen N, at every threshold
    test_rows = []
    if test.classes:
        for t in sorted(args.cls_thresholds):
            for n in sorted({1, chosen}):
                r = simulate(test, args.drives, n, t, args, args.seed + 1)
                r["split"] = args.test_split
                r["kind"] = "test (report only)"
                test_rows.append(r)

    cols = ["split", "kind", "window", "cls_threshold", "drives", "signs", "pipeline_outputs",
            "single_frame_acc", "voted_acc", "signs_announced", "first_announcement_right",
            "final_announcement_right", "wrong_announcements", "wrong_per_100_signs",
            "duplicate_announcements", "announcements_per_sign", "frames_to_announce_median",
            "frames_to_announce_mean"]
    print(f"\n{'split':<10}{'kind':<20}{'N':>3}{'thr':>6}{'single':>8}{'voted':>7}{'annc%':>7}"
          f"{'right1st':>9}{'wrong':>6}{'dup':>5}{'frames':>7}")
    for r in grid + info_rows + test_rows:
        print(f"{r['split']:<10}{r['kind']:<20}{r['window']:>3}{r['cls_threshold']:>6.2f}"
              f"{r['single_frame_acc']:>8.3f}{r['voted_acc']:>7.3f}{100 * r['signs_announced']:>7.1f}"
              f"{r['first_announcement_right']:>9.3f}{r['wrong_announcements']:>6}"
              f"{r['duplicate_announcements']:>5}{r['frames_to_announce_mean']:>7}")
    print(f"\nChosen window N = {chosen} (on {tune_name} at threshold {low}: fewest wrong announcements, "
          f"then most right first announcements, then fastest)")

    med = statistics.median(timing)
    p99 = sorted(timing)[int(0.99 * (len(timing) - 1))]
    import platform
    speed = [{"tracker_update_us_median": round(med, 1), "tracker_update_us_p99": round(p99, 1),
              "frames": len(timing), "cpu": platform.processor() or platform.machine()}]
    print(f"Tracker.update: median {med:.1f} us per frame, 99th percentile {p99:.1f} us ({len(timing)} frames)")

    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "m2_tracker.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(grid + info_rows + test_rows)
    with open(RESULTS / "m2_tracker_speed.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(speed[0]))
        w.writeheader()
        w.writerows(speed)
    draw(grid, FIGURES / "m2_tracker.png",
         f"CARLA {tune_name} crops, classifier {args.tune_classifier.name}", chosen)
    print(f"\nWrote {RESULTS}/m2_tracker.csv, m2_tracker_speed.csv and {FIGURES}/m2_tracker.png")


if __name__ == "__main__":
    main()
