r"""Speed of the whole pipeline with the tracker: detect, crop, classify, track (issue M2-09).

Run from the repository root, on the GPU, with no other GPU program open and the charger plugged in:

    python -m detector.speed --detector detector\weights\best_carla_r1.pt --classifier classifier\weights\best.pt ^
        --extra ..\datasets\carla_extra\carla_extra
    python -m detector.speed --help

What is timed: the real run_pipeline() and Tracker.update(), one frame at a time, as in the live demo.
run_pipeline is not copied here: its detect and classify calls are only wrapped with a clock. Both return
plain Python numbers, so the GPU has finished its work when the clock stops.
  detect    image to the GPU, YOLO11n at 1280 px, boxes back
  classify  all crops of the frame in one batch
  other     cutting the crops and building the result (run_pipeline minus detect and classify)
  track     Tracker.update
  total     run_pipeline + track
Reading the images from disk is NOT timed (they are loaded into memory first), and neither are CARLA itself,
drawing and video writing. The FPS here is the limit of the models, not the FPS of the live demo.

Frames: the first frames of every drive of carla_extra extra_val (1280 x 720, all weathers). Nothing is
chosen from them. Town01 and Town15 are not opened.
The first --warmup frames are run before the measurement and thrown away.

Writes report/results/m2_speed<tag>.csv (summary), report/results/m2_speed_frames<tag>.csv (every frame) and
report/figures/m2_speed<tag>.png.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import platform
import subprocess
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

FINAL = {"detector": "2e3609a303cd8010901f325a0d818cc9",     # best_carla_r1.pt
         "classifier": "6e317ca80ae05ce30b6fd11365a3cf73"}   # best_carla_v2.pt
STAGES = ["detect", "classify", "other", "track", "total"]
SPLIT = "extra_val"
CARLA_FPS = 20   # the live loop records at 20 FPS, so a frame may take 50 ms


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def load_drives(root: Path, per_drive: int) -> list[tuple[str, list[np.ndarray]]]:
    """The first per_drive frames of every drive, in driving order, as RGB arrays in memory."""
    import cv2
    with open(root / "frames.csv", newline="", encoding="utf-8") as f:
        images = [r["image"] for r in csv.DictReader(f) if r["split"] == SPLIT]
    drives: OrderedDict[str, list[str]] = OrderedDict()
    for image in sorted(images):
        drives.setdefault(Path(image).stem.rsplit("_", 1)[0], []).append(image)
    out = []
    for name, paths in drives.items():
        frames = []
        for p in paths[:per_drive]:
            bgr = cv2.imdecode(np.fromfile(str(root / p), np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                raise SystemExit(f"Could not read {root / p}")
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        out.append((name, frames))
    return out


def on_battery() -> bool:
    try:
        import psutil
        battery = psutil.sensors_battery()
        return battery is not None and not battery.power_plugged
    except Exception:
        return False


def gpu_state() -> str:
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=pstate,clocks.sm,power.draw,temperature.gpu,driver_version",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        return r.stdout.strip().splitlines()[0]
    except Exception:
        return "unknown"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--detector", type=Path, required=True, help="final detector, best_carla_r1.pt")
    p.add_argument("--classifier", type=Path, required=True, help="final classifier, best_carla_v2.pt")
    p.add_argument("--extra", type=Path, required=True, help="carla_extra folder (the one with frames.csv)")
    p.add_argument("--per-drive", type=int, default=20, help="frames per drive (default 20)")
    p.add_argument("--repeats", type=int, default=3, help="passes over the frames (default 3)")
    p.add_argument("--warmup", type=int, default=50, help="frames run first and not counted (default 50)")
    p.add_argument("--allow-other-weights", action="store_true", help="do not insist on the final weights")
    p.add_argument("--allow-cpu", action="store_true", help="run without a GPU (for a check of the code)")
    p.add_argument("--tag", default="", help="added to the output file names")
    a = p.parse_args(argv)

    weights = {"detector": a.detector, "classifier": a.classifier}
    sums = {}
    for name, path in weights.items():
        if not path.exists():
            raise SystemExit(f"{path} not found.")
        sums[name] = md5(path)
        if sums[name] != FINAL[name] and not a.allow_other_weights:
            raise SystemExit(f"{path} is not the final {name} (md5 {sums[name]}, expected {FINAL[name]}).")
    if on_battery():
        raise SystemExit("The laptop runs on battery, which slows the GPU down. Plug in the charger and run again.")

    os.environ["DETECTOR_WEIGHTS"] = str(a.detector.resolve())   # read when detector.infer is imported
    os.environ["PIPELINE_ENHANCE"] = "off"
    import torch
    import ultralytics

    import classifier.infer as clf
    import detector.pipeline as pipe
    from common.interface import CLASSIFICATION_THRESHOLD, DETECTION_THRESHOLD
    from detector import infer as det
    from detector.track import Tracker

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    if gpu is None and not a.allow_cpu:
        raise SystemExit("No GPU found by PyTorch.")
    clf.WEIGHTS_PATH = a.classifier.resolve()
    clf.load_model()
    det.load_model()
    pipe.set_classifier("real")
    pipe.set_enhancement(False)
    pipe._load_classifier()

    clock = {"detect": 0.0, "classify": 0.0, "crops": 0}
    real_detect, real_classify = pipe.detect, pipe._classify_batch

    def timed_detect(frame):
        t = time.perf_counter()
        out = real_detect(frame)
        clock["detect"] += time.perf_counter() - t
        return out

    def timed_classify(crops):
        t = time.perf_counter()
        out = real_classify(crops)
        clock["classify"] += time.perf_counter() - t
        clock["crops"] += len(crops)
        return out

    pipe.detect, pipe._classify_batch = timed_detect, timed_classify

    drives = load_drives(a.extra, a.per_drive)
    n = sum(len(f) for _, f in drives)
    if not n:
        raise SystemExit(f"No {SPLIT} frames in {a.extra}.")
    h, w = drives[0][1][0].shape[:2]
    device = gpu or "CPU"
    print(f"{device}; {n} frames of {len(drives)} drives, {w} x {h}, {a.repeats} passes; detector at {det._imgsz} px")

    flat = [f for _, frames in drives for f in frames]
    for i in range(a.warmup):
        pipe.run_pipeline(flat[i % len(flat)])
    clf.classify_batch([flat[0][:40, :40]] * 2)   # the classifier is warm even if no sign was seen
    before = gpu_state()

    rows = []
    for rep in range(1, a.repeats + 1):
        for name, frames in drives:
            tracker = Tracker()   # a new drive starts with no tracks
            for i, frame in enumerate(frames):
                clock.update(detect=0.0, classify=0.0, crops=0)
                t0 = time.perf_counter()
                detections = pipe.run_pipeline(frame)
                t1 = time.perf_counter()
                tracker.update(detections)
                t2 = time.perf_counter()
                ms = {"detect": clock["detect"], "classify": clock["classify"],
                      "other": t1 - t0 - clock["detect"] - clock["classify"], "track": t2 - t1, "total": t2 - t0}
                rows.append({"pass": rep, "drive": name, "frame": i, "crops": clock["crops"],
                             **{k: round(1000 * v, 4) for k, v in ms.items()}})
        part = [r["total"] for r in rows if r["pass"] == rep]
        print(f"  pass {rep}: mean {np.mean(part):.1f} ms per frame", flush=True)
    after = gpu_state()

    groups = [("all frames", rows), ("frames without a detected sign", [r for r in rows if r["crops"] == 0]),
              ("frames with 1 sign", [r for r in rows if r["crops"] == 1]),
              ("frames with 2 or more signs", [r for r in rows if r["crops"] >= 2])]
    summary = []
    for group, sel in groups:
        for stage in STAGES if sel else []:
            v = np.array([r[stage] for r in sel])
            summary.append({"group": group, "frames": len(sel), "stage": stage, "mean_ms": round(v.mean(), 3),
                            "median_ms": round(np.median(v), 3), "p95_ms": round(np.percentile(v, 95), 3),
                            "max_ms": round(v.max(), 3),
                            "fps_from_mean": round(1000 / v.mean(), 1) if stage == "total" else ""})
    results, figures = Path("report/results"), Path("report/figures")
    results.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    notes = [f"detector {a.detector.name} md5 {sums['detector']}; classifier {a.classifier.name} md5 {sums['classifier']}",
             f"device {device}; torch {torch.__version__}; ultralytics {ultralytics.__version__}; python {platform.python_version()}; {platform.system()}",
             f"{n} {SPLIT} frames of {len(drives)} drives x {a.repeats} passes, {w} x {h}, detector at {det._imgsz} px, "
             f"warm-up {a.warmup} frames not counted; thresholds {DETECTION_THRESHOLD} and {CLASSIFICATION_THRESHOLD}; enhancement off",
             f"GPU before (pstate, clock, power, temperature, driver): {before}; after: {after}"]
    out = results / f"m2_speed{a.tag}.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        f.writelines(f"# {line}\n" for line in notes)
        wr = csv.DictWriter(f, fieldnames=list(summary[0]))
        wr.writeheader()
        wr.writerows(summary)
    with open(results / f"m2_speed_frames{a.tag}.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    totals = np.array([r["total"] for r in rows])
    means = {s: float(np.mean([r[s] for r in rows])) for s in STAGES}
    plot(means, totals, device, figures / f"m2_speed{a.tag}.png")

    print(f"\n{'group':<32}{'frames':>7}  {'stage':<9}{'mean':>8}{'median':>8}{'p95':>8}   ms")
    for r in summary:
        if r["group"] == "all frames" or r["stage"] == "total":
            fps = f"  = {r['fps_from_mean']} FPS" if r["stage"] == "total" else ""
            print(f"{r['group']:<32}{r['frames']:>7}  {r['stage']:<9}{r['mean_ms']:>8.2f}{r['median_ms']:>8.2f}{r['p95_ms']:>8.2f}{fps}")
    limit = 1000 / CARLA_FPS
    print(f"\nFrames under {limit:.0f} ms ({CARLA_FPS} FPS): {100 * np.mean(totals < limit):.1f}%")
    print(f"GPU before: {before}\nGPU after:  {after}")
    print(f"Wrote {out}, {results / f'm2_speed_frames{a.tag}.csv'} and {figures / f'm2_speed{a.tag}.png'}")


def plot(means: dict, totals: np.ndarray, device: str, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    limit = 1000 / CARLA_FPS
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
    stages = STAGES[:-1]
    bars = a1.barh(stages[::-1], [means[s] for s in stages[::-1]], color="C0")
    a1.bar_label(bars, labels=[f"{means[s]:.2f} ms" for s in stages[::-1]], padding=4)
    a1.set_xlim(0, 1.2 * max(means[s] for s in stages))
    a1.set_xlabel("mean time per frame (ms)")
    a1.set_title(f"Where the time goes (total {means['total']:.1f} ms = {1000 / means['total']:.0f} FPS)")
    top = max(1.15 * float(np.percentile(totals, 99.5)), 1.1 * limit)
    hidden = int((totals > top).sum())
    a2.hist(totals[totals <= top], bins=50, color="C0")
    a2.axvline(limit, color="k", ls="--", label=f"{limit:.0f} ms = {CARLA_FPS} FPS")
    a2.axvline(float(np.percentile(totals, 95)), color="C3", ls=":", label=f"95% of the frames are under {np.percentile(totals, 95):.1f} ms")
    a2.set_xlim(0, top)
    a2.set_xlabel("total time of a frame (ms)" + (f"; {hidden} slower frames not shown" if hidden else ""))
    a2.set_ylabel("frames")
    a2.set_title("Total time per frame")
    a2.legend(fontsize=9)
    fig.suptitle(f"Pipeline with tracker, one frame at a time, {device}")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
